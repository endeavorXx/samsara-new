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
        self.bg = cv.createBackgroundSubtractorMOG2(
            history=220,
            varThreshold=40,
            detectShadows=True,
        )

        self.in_event = False
        self.event_frames = 0
        self.cooldown = 0

        self.sample_every = 12
        self.max_event_frames = 110

        self.roi_frac = (0.12, 0.40, 0.90, 0.96)

        self.motion_area_frac_on = 0.020
        self.motion_area_frac_off = 0.0065
        self.min_box_area_frac = 0.014
        self.min_solidity = 0.17
        self.min_fill_ratio = 0.006
        self.edge_density_on = 0.020

        self.heartbeat_every = 18

    def _roi(self, h, w):
        x0 = int(self.roi_frac[0] * w)
        y0 = int(self.roi_frac[1] * h)
        x1 = int(self.roi_frac[2] * w)
        y1 = int(self.roi_frac[3] * h)
        x0 = max(0, min(w - 1, x0))
        x1 = max(1, min(w, x1))
        y0 = max(0, min(h - 1, y0))
        y1 = max(1, min(h, y1))
        return x0, y0, x1, y1

    def map(self, data):
        image = data.get("image")
        if image is None:
            data["skip_llm"] = True
            return data

        h, w = image.shape[:2]
        x0, y0, x1, y1 = self._roi(h, w)
        roi = image[y0:y1, x0:x1]

        small = cv.resize(roi, (0, 0), fx=0.5, fy=0.5, interpolation=cv.INTER_AREA)
        gray = cv.cvtColor(small, cv.COLOR_BGR2GRAY)
        gray = cv.GaussianBlur(gray, (5, 5), 0)

        fg = self.bg.apply(gray)
        _, fg_bin = cv.threshold(fg, 215, 255, cv.THRESH_BINARY)

        fg_bin = cv.morphologyEx(fg_bin, cv.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
        fg_bin = cv.morphologyEx(fg_bin, cv.MORPH_CLOSE, np.ones((7, 7), np.uint8), iterations=2)

        contours, _ = cv.findContours(fg_bin, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

        roi_area = float(gray.shape[0] * gray.shape[1])
        motion_area = 0.0
        best_bbox_area = 0.0
        best_solidity = 0.0

        for c in contours:
            area = float(cv.contourArea(c))
            if area <= 0:
                continue
            x, y, bw, bh = cv.boundingRect(c)
            bbox_area = float(bw * bh)
            if bbox_area <= 0:
                continue
            solidity = area / bbox_area
            if bbox_area > best_bbox_area:
                best_bbox_area = bbox_area
                best_solidity = solidity
            motion_area += area

        motion_frac = motion_area / roi_area if roi_area > 0 else 0.0
        best_bbox_frac = best_bbox_area / roi_area if roi_area > 0 else 0.0
        fill_ratio = float(np.count_nonzero(fg_bin)) / roi_area if roi_area > 0 else 0.0

        edges = cv.Canny(gray, 60, 160)
        edge_density = float(np.count_nonzero(edges)) / roi_area if roi_area > 0 else 0.0

        if self.cooldown > 0:
            self.cooldown -= 1

        triggered_on = (
            (motion_frac >= self.motion_area_frac_on)
            and (fill_ratio >= self.min_fill_ratio)
            and (edge_density >= self.edge_density_on)
            and (best_bbox_frac >= self.min_box_area_frac)
            and (best_solidity >= self.min_solidity)
            and (self.cooldown == 0)
        )

        if not self.in_event and triggered_on:
            self.in_event = True
            self.event_frames = 0

        should_call = False
        if self.in_event:
            self.event_frames += 1

            should_call = (
                (self.event_frames <= 2)
                or ((self.event_frames % self.sample_every) == 0)
                or ((self.event_frames % self.heartbeat_every) == 0)
            )

            if (motion_frac <= self.motion_area_frac_off) or (self.event_frames >= self.max_event_frames):
                self.in_event = False
                self.event_frames = 0
                self.cooldown = 10

        data["skip_llm"] = not should_call if self.in_event else True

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
                choices = ("ABC", "QRF6J24", "SKIP", "FILTER")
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
                data["car_plate"] = split_answer[0]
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

        result["Query"] = "repeating_license_plates_aider_iter3"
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
    
#Keep only the distinct plates
class MapCountPlates(MapFunction):
    def map(self, data): 
        res = {}
        for dic in data["Result"]: 
            if dic["plate"] == "PLATE" : #LLM answers the string "plate" if a car is present but it cannot identify the plate. We avoid including that in the result
                continue

            if dic["plate"] in res:
                res[dic["plate"]] = res[dic["plate"]] + 1

            else:
                res[dic["plate"]] = 1

        res = [k for k, v in res.items() if v >= 2] #keep only keys with count bigger than 2 (repeating plates)
        data["Result"] = res 
        return data

###########################

from pyflink.common import Configuration
config_flink = Configuration()
config_flink.set_string("python.fn-execution.bundle.size", "1")
config_flink.set_string("python.fn-execution.bundle.time", "100")
env = StreamExecutionEnvironment.get_execution_environment(config_flink)

#env.add_jars("file:///opt/flink/lib/flink-connector-kafka-3.4.0-1.20.jar", "file:///opt/flink/lib/kafka-clients-3.4.0.jar")

prompt_extraction = """
Analyze the image and follow these rules: If no car is visible, return the string "skip" and stop. If a car is visible, determine its license plate: if any part of it is readable, return it as a string; if not readable, return the string "plate". Output exactly a single final string containing the license plate. Do not add any punctuation. Do not add any extra text or explanation. Examples of valid outputs (do not copy, take as an example): ABC1234; plate; SMG.
"""

kafka_source = KafkaSource.builder()\
    .set_bootstrap_servers("localhost:9092")\
    .set_group_id("group_repeating_license_plates_aider_iter3")\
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
                                .map(MapCountPlates())

kafka_sink = KafkaSink.builder() \
                      .set_bootstrap_servers("localhost:9092") \
                      .set_record_serializer(KafkaRecordSerializationSchema.builder()
                                                                           .set_topic("repeating_license_plates_aider_iter3")
                                                                           .set_value_serialization_schema(SimpleStringSchema())
                                                                           .build()) \
                      .build()

result_stream.map(lambda x : ujson.dumps(x)).map(lambda x: x, Types.STRING()).sink_to(kafka_sink)

env.execute("repeating_license_plates_aider_iter3")
