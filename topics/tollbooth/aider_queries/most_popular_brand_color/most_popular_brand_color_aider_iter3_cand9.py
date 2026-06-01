import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')))
import glob
import logging
import time
import base64
import requests
import random
import datetime
import ujson

import numpy as np
import cv2 as cv

from pyflink.common import Encoder, Types, Time, WatermarkStrategy, Duration
from pyflink.common.serialization import SimpleStringSchema
from pyflink.common.watermark_strategy import TimestampAssigner

from pyflink.datastream import StreamExecutionEnvironment
from pyflink.datastream.connectors.file_system import FileSource, StreamFormat, FileSink, OutputFileConfig, RollingPolicy
from pyflink.datastream.connectors.kafka import FlinkKafkaConsumer, KafkaSink, KafkaRecordSerializationSchema, KafkaSource, KafkaOffsetsInitializer
from pyflink.datastream.functions import MapFunction, ReduceFunction, ProcessWindowFunction, ProcessAllWindowFunction, FilterFunction, ProcessFunction
from pyflink.datastream.window import TumblingEventTimeWindows, TumblingProcessingTimeWindows

from llm_call import prompt_llm

with open('./config.json') as f:
    config = ujson.load(f)

FPS = config["system"]["input_fps"]
WINDOW_SIZE = config["system"]["window_size"]
SKIP_AMOUNT = config["system"]["skip_amount"]

LLM = config["LLM"]


### MAP FUNCTIONS #########
class MapDecodeStream(MapFunction):
    
    def map(self, encoded_data):

        decoded_data = ujson.loads(encoded_data)
        
        # Decode the image  
        decoded_image = base64.b64decode(decoded_data["frame"])
        np_data = np.fromstring(decoded_image,np.uint8)
        image = cv.imdecode(np_data, cv.IMREAD_UNCHANGED)

        return {
            "image" : image,
            "frame_id": decoded_data["frame_id"],
            "annotation" : {
                "plate": decoded_data["plate"].upper(),
                "brand": decoded_data["brand"].upper(),
                "color": decoded_data["color"].upper()
            },
            "sent" : decoded_data["sent"],
            "in" : time.time()
        }

###############################################################################
# CV FILTER: MOG2 Background Subtraction (from agentic pipeline_iter3_cand9)
#
# Replaces the simple crop+resize preprocessing with a stateful background
# subtraction filter that sets data["skip_llm"] = True/False.
# This avoids sending empty / background-only frames to the LLM.
###############################################################################
class MapCVFilter(MapFunction):
    """
    Conservative gating via MOG2 background subtraction.
    - Tighter ROI to reduce background motion noise.
    - Entry streak persistence to avoid 1-frame triggers.
    - Anti-shadow suppression.
    - Blob dominance + extent checks.
    - Peak-frame preference.
    """

    def open(self, runtime_context):
        self.bg = cv.createBackgroundSubtractorMOG2(
            history=380, varThreshold=23, detectShadows=True
        )

        self.vehicle_present = False
        self.last_call_ts = 0.0
        self.last_occupancy = 0.0

        self.fg_ema = 0.0
        self.ema_alpha = 0.28

        # Stronger persistence to avoid 1-frame triggers
        self.enter_streak = 0
        self.enter_streak_needed = 3

        # Tunables (conservative)
        self.min_fg_ratio_enter = 0.055
        self.min_fg_ratio_exit = 0.015
        self.min_area_ratio_trigger = 0.085
        self.min_time_between_calls_s = 1.25
        self.refresh_interval_s = 4.8
        self.peak_improve_ratio = 1.34

        # Sanity checks (strict)
        self.min_blob_area_ratio = 0.034
        self.min_blob_extent = 0.30
        self.min_laplacian_var = 52.0
        self.min_edge_ratio = 0.055
        self.max_shadow_ratio = 0.50

        # Candidate tracking (peak-ish requirement)
        self._cand_streak = 0
        self._cand_streak_needed = 2
        self._best_cand_fg = 0.0

    def _roi(self, img):
        h, w = img.shape[:2]
        x0 = int(w * 0.28)
        x1 = int(w * 0.72)
        y0 = int(h * 0.40)
        y1 = int(h * 0.94)
        return img[y0:y1, x0:x1], (x0, y0, x1, y1)

    def _fg_mask(self, roi_bgr):
        fg = self.bg.apply(roi_bgr)
        shadow_ratio = float(np.count_nonzero(fg == 127)) / float(fg.size)
        fg = cv.threshold(fg, 215, 255, cv.THRESH_BINARY)[1]
        fg = cv.medianBlur(fg, 5)
        fg = cv.morphologyEx(fg, cv.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
        fg = cv.dilate(fg, np.ones((3, 3), np.uint8), iterations=2)
        return fg, shadow_ratio

    def _stats(self, roi_bgr, fg_mask):
        area = float(fg_mask.shape[0] * fg_mask.shape[1])
        fg_ratio = float(cv.countNonZero(fg_mask)) / area

        contours, _ = cv.findContours(fg_mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        blob_ratio = 0.0
        blob_extent = 0.0
        if contours:
            c = max(contours, key=cv.contourArea)
            blob_area = float(cv.contourArea(c))
            blob_ratio = blob_area / area
            x, y, w, h = cv.boundingRect(c)
            blob_extent = blob_area / float(max(1, w * h))

        gray = cv.cvtColor(roi_bgr, cv.COLOR_BGR2GRAY)
        sharp = float(cv.Laplacian(gray, cv.CV_64F).var())

        edges = cv.Canny(gray, 70, 180)
        edge_ratio = float(cv.countNonZero(edges)) / area

        return fg_ratio, blob_ratio, blob_extent, sharp, edge_ratio

    def _sane_for_llm(self, shadow_ratio, sharp, blob_ratio, blob_extent, edge_ratio):
        if shadow_ratio > self.max_shadow_ratio:
            return False
        if sharp < self.min_laplacian_var:
            return False
        if blob_ratio < self.min_blob_area_ratio:
            return False
        if blob_extent < self.min_blob_extent:
            return False
        if edge_ratio < self.min_edge_ratio:
            return False
        return True

    def map(self, data):
        image = data.get("image")
        now = time.time()
        data["skip_llm"] = True

        if image is None:
            return data

        roi, roi_rect = self._roi(image)
        fg_mask, shadow_ratio = self._fg_mask(roi)
        fg_ratio, blob_ratio, blob_extent, sharp, edge_ratio = self._stats(roi, fg_mask)

        # EMA for stability
        if self.fg_ema <= 0.0:
            self.fg_ema = fg_ratio
        else:
            self.fg_ema = (self.ema_alpha * fg_ratio) + ((1.0 - self.ema_alpha) * self.fg_ema)

        if (not self.vehicle_present) and (self.fg_ema >= self.min_fg_ratio_enter):
            self.enter_streak += 1
        else:
            self.enter_streak = 0

        entered = (not self.vehicle_present) and (self.enter_streak >= self.enter_streak_needed)
        exited = self.vehicle_present and (self.fg_ema <= self.min_fg_ratio_exit)

        if entered:
            self.vehicle_present = True
            self.last_occupancy = max(self.last_occupancy, fg_ratio)
            self.enter_streak = 0
            self._cand_streak = 0
            self._best_cand_fg = 0.0

        if exited:
            self.vehicle_present = False
            self.last_occupancy = 0.0
            self._cand_streak = 0
            self._best_cand_fg = 0.0

        time_ok = (now - self.last_call_ts) >= self.min_time_between_calls_s

        if entered and time_ok:
            ok = self._sane_for_llm(shadow_ratio, sharp, blob_ratio, blob_extent, edge_ratio)
            if ok:
                self._cand_streak = 1
                self._best_cand_fg = max(self._best_cand_fg, fg_ratio)
            return data

        if self.vehicle_present:
            ok = self._sane_for_llm(shadow_ratio, sharp, blob_ratio, blob_extent, edge_ratio)
            if ok:
                self._cand_streak = min(self._cand_streak + 1, self._cand_streak_needed)
                self._best_cand_fg = max(self._best_cand_fg, fg_ratio)
            else:
                self._cand_streak = 0
                self._best_cand_fg = 0.0

            improved = (
                fg_ratio >= self.min_area_ratio_trigger
                and fg_ratio >= (self.last_occupancy * self.peak_improve_ratio)
                and time_ok
            )
            refresh_due = (now - self.last_call_ts) >= self.refresh_interval_s
            should_try = improved or (refresh_due and fg_ratio >= self.min_area_ratio_trigger)

            if should_try and time_ok:
                peakish = fg_ratio >= (self._best_cand_fg * 0.985) if self._best_cand_fg > 0 else False
                if ok and (self._cand_streak >= self._cand_streak_needed) and peakish:
                    data["skip_llm"] = False
                    self.last_call_ts = now
                    self.last_occupancy = max(self.last_occupancy, fg_ratio)
                    self._cand_streak = 0
                    self._best_cand_fg = 0.0
                    return data

        return data


class MapLLMExtraction(MapFunction): 
    def __init__(self, prompt):
        self.prompt = prompt

    def map(self, data):

        global LLM

        answer = ""
        llm = ""

        start = time.time()

        if data.get("skip_llm", False):
            answer = "SKIPPED"
            llm = "NO CALL"
        else:
            if LLM == "Test":
                choices = ("AUDI RED", "AUDI BLACK", "SKIP", "FILTER")
                answer = choices[np.random.randint(len(choices), size=1)[0]]
                llm = "test"
                time.sleep(0.25)        

            else:
                llm = LLM
                answer = prompt_llm(llm, data["image"],self.prompt)

        end = time.time()
     
        data["llm_time"] = end-start
        data["llm"] = llm
        data["error"] = False #Check if answer was invalid
        data["error_reason"] = "" #Why answer was invalid
        data["car_presence"] = "" #Is there a car in the image?
        data["car_color"] = "" #Color of the car
        data["car_plate"] = "" #Plate of the car
        data["car_brand"] = ""

        split_answer = answer.upper().split()
        if len(split_answer) == 1:
            if split_answer[0] == "SKIP":
                data["car_presence"] = "SKIPPED"

            elif split_answer[0] == "SKIPPED": #We are already skipping
                data["car_presence"] = "NO"
            
            else: 
                data["error"] = True
                data["error_reason"] = "LLM answered with 1 word different from 'skip'"
 
        elif len(split_answer) == 2:
            data["car_presence"] = "YES"
            data["car_brand"] = split_answer[0]
            data["car_color"] = split_answer[1]

        else: #any other case is an error
            data["error"] = True
            data["error_reason"] = "LLM answer is longer than 1 word"
            
        data["image"] = "" #remove the image as it is not needed
        return data

#To aggregate after a Window we just create a single object with all the results concatenated. Then we can compute the function we want
class ReduceWindowResults(ReduceFunction):

    def reduce(self, value1, value2):
        if LLM == "Test": #If we are debugging just output everything for inspection
            return {
                "Query": value1["Query"],
                "LLM": [*value1["LLM"], *value2["LLM"]],

                "Error": [*value1["Error"], *value2["Error"]],
                "Error_reason": [*value1["Error_reason"], *value2["Error_reason"]],

                "Ingested": [*value1["Ingested"], *value2["Ingested"]],
                "Result" : [*value1["Result"], *value2["Result"]],
                "Car Presence": [*value1["Car Presence"], *value2["Car Presence"]],
                "Ground Truth" : [*value1["Ground Truth"], *value2["Ground Truth"]],
                "Frame Latency": [*value1["Frame Latency"], *value2["Frame Latency"]],
                "LLM Latency" : [*value1["LLM Latency"], *value2["LLM Latency"]],
                "Frame ID": [*value1["Frame ID"], *value2["Frame ID"]]
            }
        else:
           return {
                "Query": value1["Query"],
                "Result" : [*value1["Result"], *value2["Result"]], #We will do the real "reduction" later when computing performances
                "Ground Truth" : [*value1["Ground Truth"], *value2["Ground Truth"]],
                "Ingested": [*value1["Ingested"], *value2["Ingested"]], #Ingestion time to help us compute the window latency
                "Frame Latency": [*value1["Frame Latency"], *value2["Frame Latency"]],
                "LLM Latency" : [*value1["LLM Latency"], *value2["LLM Latency"]],
            } 



# We slightly modify this function to make it easy to apply a reduce after the window by returning lists of values
class MapAddMetrics(MapFunction):
    def map(self, data):

        result = {}

        result["Query"] = "most_popular_brand_color_aider_iter3_cand9"
        result["LLM"] = [data["llm"]] 

        result["Error"] = [data["error"]]
        result["Error_reason"] = [data["error_reason"]]

        result["Result"] = [{"plate": data["car_plate"], "brand":data["car_brand"], "color": data["car_color"]}]
        result["Car Presence"] = [data["car_presence"]]
        result["Ground Truth"] = [data["annotation"]]

        result["Sent"] = [data["sent"]]
        result["Ingested"] = [data["in"]]
        result["Frame Latency"] = [time.time() - data["in"]]
        result["LLM Latency"] = [data["llm_time"]]
        result["Frame ID"] = [data["frame_id"]]


        return result 
    
class MapPopularCombination(MapFunction):
    def map(self, data): 

        res = {}
        for dic in data["Result"]: 
            if dic["color"] == "COLOR" or dic["brand"] == "BRAND" : 
                continue

            if dic["color"] == "GREY": #uniform gray and grey, the LLM might mess up
                dic["color"] = "GRAY"

            composed_key = (dic["color"], dic["brand"])

            if composed_key[0] == "" or composed_key[1] == "":
                continue

            if composed_key in res:
                res[composed_key] +=1
            else:
                res[composed_key] = 1

        if len(res) == 0:
            data["Result"] = ("", "")
        else:
            data["Result"] = max(res, key=res.get, default=None) 

        return data
  
###########################

from pyflink.common import Configuration
config_flink = Configuration()
config_flink.set_string("python.fn-execution.bundle.size", "1")
config_flink.set_string("python.fn-execution.bundle.time", "100")
env = StreamExecutionEnvironment.get_execution_environment(config_flink)

#env.add_jars("file:///opt/flink/lib/flink-connector-kafka-3.4.0-1.20.jar", "file:///opt/flink/lib/kafka-clients-3.4.0.jar")

prompt_extraction = """
Analyze the image and follow these rules: If no car is visible, return the string "skip" and stop. If a car is visible, determine its brand and its color. For the brand: if clearly identifiable, return a string containing the exact brand name in lowercase (e.g. "renault"); if not identifiable, return the string "brand". For the color: if clearly identifiable, return a string containing the exact color name in lowercase (e.g., "red", "black"); if not identifiable, return the string "color". Output exactly a single final string with the result from the brand and color analysis in this exact order (brand, color). Do not add any punctuation. Do not add any extra text or explanation. Examples of valid outputs (do not copy, take as an example): renault red; audi color; brand black.
"""

kafka_source = KafkaSource.builder()\
    .set_bootstrap_servers("localhost:9092")\
    .set_group_id("group_most_popular_brand_color_aider_iter3_cand9")\
    .set_topics("tollbooth_video")\
    .set_starting_offsets(KafkaOffsetsInitializer.earliest())\
    .set_value_only_deserializer(SimpleStringSchema())\
    .build()

watermark_strategy = WatermarkStrategy.for_monotonous_timestamps().with_timestamp_assigner(lambda event, _ : ujson.loads(event)["timestamp"])

video_stream = env.from_source(kafka_source, watermark_strategy, "Kafka Source")

# DECODE STREAM ###
decoded_video_stream = video_stream.map(MapDecodeStream())

# CV FILTER (Agentic iter3 cand9 CV filter) #
filtered_stream = decoded_video_stream.map(MapCVFilter())

# SEND FRAME TO LLM ###
llm_answer_extract = filtered_stream.map(MapLLMExtraction(prompt_extraction))

result_stream = llm_answer_extract.map(MapAddMetrics())\
                                .window_all(TumblingEventTimeWindows.of(Time.seconds(WINDOW_SIZE)))\
                                .reduce(ReduceWindowResults())\
                                .map(MapPopularCombination())

kafka_sink = KafkaSink.builder() \
                      .set_bootstrap_servers("localhost:9092") \
                      .set_record_serializer(KafkaRecordSerializationSchema.builder()
                                                                           .set_topic("most_popular_brand_color_aider_iter3_cand9")
                                                                           .set_value_serialization_schema(SimpleStringSchema())
                                                                           .build()) \
                      .build()

result_stream.map(lambda x : ujson.dumps(x)).map(lambda x: x, Types.STRING()).sink_to(kafka_sink)

env.execute("most_popular_brand_color_aider_iter3_cand9")
