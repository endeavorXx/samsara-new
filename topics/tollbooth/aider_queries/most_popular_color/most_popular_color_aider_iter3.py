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
# CV FILTER: Iter3 Candidate
# Replaces simple crop+resize with background subtraction and shape analysis
###############################################################################
class MapCVFilter(MapFunction):
    def open(self, runtime_context):
        self.bg = cv.createBackgroundSubtractorMOG2(history=260, varThreshold=33, detectShadows=False)

        self.state = "empty"
        self.presence_streak = 0
        self.absence_streak = 0

        self.peak_area = 0.0
        self.peak_frame_index = -1

        self.frame_index = 0
        self.last_llm_frame = -10**9
        self.last_vehicle_enter_frame = -10**9

        # Debounce (recall-friendly)
        self.min_presence_frames = 2
        self.min_absence_frames = 4

        # Thresholds (enter easier, stay similar)
        self.min_fg_ratio_enter = 0.014
        self.min_fg_ratio_stay = 0.010
        self.max_fg_ratio_noise = 0.62

        # Post-filter sanity checks for *LLM calls*
        self.call_min_largest_blob_ratio = 0.0045
        self.call_min_mask_fill_ratio = 0.45
        self.call_min_fg_ratio = 0.012

        # LLM gating
        self.cooldown_frames = 8
        self.refresh_every_n = 24
        self.min_vehicle_frames_before_llm = 1
        self.max_skip_while_vehicle = 18
        self._skip_streak_vehicle = 0

    def _get_roi(self, image):
        h, w = image.shape[:2]
        x1 = int(w * 0.14)
        x2 = int(w * 0.86)
        y1 = int(h * 0.40)
        y2 = int(h * 0.97)
        return image[y1:y2, x1:x2], (x1, y1, x2, y2)

    def _fg_mask(self, roi_bgr):
        gray = cv.cvtColor(roi_bgr, cv.COLOR_BGR2GRAY)
        gray = cv.GaussianBlur(gray, (5, 5), 0)

        fg = self.bg.apply(gray)

        k = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
        fg = cv.morphologyEx(fg, cv.MORPH_CLOSE, k, iterations=1)
        return fg

    def _fg_stats(self, fg_mask):
        total = float(fg_mask.shape[0] * fg_mask.shape[1])
        fg_pixels = float(cv.countNonZero(fg_mask))
        fg_ratio = (fg_pixels / total) if total > 0 else 0.0

        if fg_pixels <= 0 or total <= 0:
            return fg_ratio, 0.0, 0.0, 0.0

        num, _, stats, _ = cv.connectedComponentsWithStats(fg_mask, connectivity=8)
        largest = 0
        for i in range(1, num):
            area = int(stats[i, cv.CC_STAT_AREA])
            if area > largest:
                largest = area

        largest_blob_ratio = float(largest) / total if total > 0 else 0.0
        mask_fill_ratio = float(largest) / fg_pixels if fg_pixels > 0 else 0.0
        return fg_ratio, float(largest), largest_blob_ratio, mask_fill_ratio

    def map(self, data):
        self.frame_index += 1
        image = data.get("image")
        if image is None:
            data["skip_llm"] = True
            return data

        roi, (x1, y1, x2, y2) = self._get_roi(image)
        fg_mask = self._fg_mask(roi)
        fg_ratio, largest_area, largest_blob_ratio, mask_fill_ratio = self._fg_stats(fg_mask)

        if fg_ratio >= self.max_fg_ratio_noise:
            self.presence_streak = 0
            self.absence_streak += 1
            self._skip_streak_vehicle = 0
            data["skip_llm"] = True
            return data

        fg_th = self.min_fg_ratio_enter if self.state == "empty" else self.min_fg_ratio_stay
        present_now = fg_ratio >= fg_th

        if present_now:
            self.presence_streak += 1
            self.absence_streak = 0
        else:
            self.absence_streak += 1
            self.presence_streak = 0

        if self.state == "empty":
            if self.presence_streak >= self.min_presence_frames:
                self.state = "vehicle"
                self.last_vehicle_enter_frame = self.frame_index
                self.peak_area = 0.0
                self.peak_frame_index = self.frame_index
                self._skip_streak_vehicle = 0
        else:
            if self.absence_streak >= self.min_absence_frames:
                self.state = "empty"
                self.peak_area = 0.0
                self.peak_frame_index = -1
                self._skip_streak_vehicle = 0

        if self.state == "vehicle" and fg_ratio > self.peak_area:
            self.peak_area = fg_ratio
            self.peak_frame_index = self.frame_index

        # Post-filter sanity for calling
        call_sane = (
            (fg_ratio >= self.call_min_fg_ratio) and
            (largest_blob_ratio >= self.call_min_largest_blob_ratio) and
            (mask_fill_ratio >= self.call_min_mask_fill_ratio)
        )

        should_call = False
        if self.state == "vehicle":
            near_peak = (self.frame_index - self.peak_frame_index) in (0, 1)
            cooled_down = (self.frame_index - self.last_llm_frame) >= self.cooldown_frames
            periodic_refresh = (self.frame_index - self.last_llm_frame) >= self.refresh_every_n
            vehicle_mature = (self.frame_index - self.last_vehicle_enter_frame) >= self.min_vehicle_frames_before_llm

            if cooled_down and vehicle_mature and near_peak and call_sane:
                should_call = True
            elif cooled_down and periodic_refresh and vehicle_mature and call_sane:
                should_call = True
            else:
                self._skip_streak_vehicle += 1
                if cooled_down and (self._skip_streak_vehicle >= self.max_skip_while_vehicle):
                    if call_sane:
                        should_call = True
                        self._skip_streak_vehicle = 0

        data["skip_llm"] = not should_call
        if should_call:
            self.last_llm_frame = self.frame_index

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
                choices = ("RED", "BLACK", "SKIP", "FILTER")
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

        split_answer = answer.upper().split()
        if len(split_answer) == 1:
            if split_answer[0] == "SKIP":
                data["car_presence"] = "SKIPPED"
            elif split_answer[0] == "SKIPPED": #We are already skipping
                data["car_presence"] = "NO"
            else: 
                data["car_presence"] = "YES"
                data["car_color"] = split_answer[0]

        else: #Answer is not valid
            data["error"] = True 
            data["error_reason"] = "LLM answered with too many words"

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

        result["Query"] = "most_popular_color_aider_iter3"
        result["LLM"] = [data["llm"]] 

        result["Error"] = [data["error"]]
        result["Error_reason"] = [data["error_reason"]]

        result["Result"] = [{"plate": data["car_plate"], "brand":"", "color": data["car_color"]}]
        result["Car Presence"] = [data["car_presence"]]
        result["Ground Truth"] = [data["annotation"]]

        result["Sent"] = [data["sent"]]
        result["Ingested"] = [data["in"]]
        result["Frame Latency"] = [time.time() - data["in"]]
        result["LLM Latency"] = [data["llm_time"]]
        result["Frame ID"] = [data["frame_id"]]

        return result 
    
#Compute most popular color
class MapPopularColor(MapFunction):
    def map(self, data): 

        res = {}
        for dic in data["Result"]: 
            if dic["color"] == "COLOR" or dic["color"] == "": #LLM answers the string "color" if a car is present but it cannot identify the color. We avoid including that in the result
                continue

            if dic["color"] == "GREY": #uniform gray and grey, the LLM might mess up
                dic["color"] = "GRAY"

            if dic["color"] in res:
                res[dic["color"]] = res[dic["color"]] + 1

            else:
                res[dic["color"]] = 1

        if len(res) == 0:
            data["Result"] = ""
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
Analyze the image and follow these rules: If no car is visible, return the string "skip" and stop. If a car is visible, determine its color: if clearly identifiable, return a string containing the exact color name in lowercase (e.g., "red", "black"); if not identifiable, return the string "color". Output exactly a single final string with the result from the color analysis. Do not add any punctuation. Do not add any extra text or explanation. Examples of valid outputs (do not copy, take as an example): red; color; black.
"""

kafka_source = KafkaSource.builder()\
    .set_bootstrap_servers("localhost:9092")\
    .set_group_id("group_most_popular_color_aider_iter3")\
    .set_topics("tollbooth_video")\
    .set_starting_offsets(KafkaOffsetsInitializer.earliest())\
    .set_value_only_deserializer(SimpleStringSchema())\
    .build()

watermark_strategy = WatermarkStrategy.for_monotonous_timestamps().with_timestamp_assigner(lambda event, _ : ujson.loads(event)["timestamp"])

video_stream = env.from_source(kafka_source, watermark_strategy, "Kafka Source")

# DECODE STREAM ###
decoded_video_stream = video_stream.map(MapDecodeStream())

# CV FILTER (Agentic iter3 CV filter) #
filtered_stream = decoded_video_stream.map(MapCVFilter())

# SEND FRAME TO LLM ###
llm_answer_extract = filtered_stream.map(MapLLMExtraction(prompt_extraction))

result_stream = llm_answer_extract.map(MapAddMetrics())\
                                .window_all(TumblingEventTimeWindows.of(Time.seconds(WINDOW_SIZE)))\
                                .reduce(ReduceWindowResults())\
                                .map(MapPopularColor())

kafka_sink = KafkaSink.builder() \
                      .set_bootstrap_servers("localhost:9092") \
                      .set_record_serializer(KafkaRecordSerializationSchema.builder()
                                                                           .set_topic("most_popular_color_aider_iter3")
                                                                           .set_value_serialization_schema(SimpleStringSchema())
                                                                           .build()) \
                      .build()

result_stream.map(lambda x : ujson.dumps(x)).map(lambda x: x, Types.STRING()).sink_to(kafka_sink)

env.execute("most_popular_color_aider_iter3")
