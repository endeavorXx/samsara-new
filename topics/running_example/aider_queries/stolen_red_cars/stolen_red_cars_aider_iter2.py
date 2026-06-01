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
# CV FILTER (from Agentic pipeline_iter2)
# Replaces simple crop+resize preprocessing with event-preservation gating
###############################################################################
class MapCVFilter(MapFunction):
    def open(self, runtime_context):
        self.bgsub = cv.createBackgroundSubtractorMOG2(
            history=575, varThreshold=42, detectShadows=False
        )

        self.in_event = False
        self.event_frames = 0
        self.best_score = 0.0
        self.best_image = None
        self.sent_entry = False
        self.sent_best = False

        self.empty_streak = 0
        self.present_streak = 0

        self.roi_rel = (0.16, 0.32, 0.84, 0.92)
        self.min_fg_ratio_start = 0.052
        self.min_fg_ratio_end = 0.013
        self.min_bbox_area_ratio = 0.026
        self.entry_warmup_frames = 2
        self.force_best_after_frames = 8
        self.max_event_frames = 90

        self.min_sharpness_send = 24.0
        self.min_brightness_send = 22.0

        self.kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))

    def _roi(self, image):
        h, w = image.shape[:2]
        x1 = int(self.roi_rel[0] * w)
        y1 = int(self.roi_rel[1] * h)
        x2 = int(self.roi_rel[2] * w)
        y2 = int(self.roi_rel[3] * h)
        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))
        x2 = max(x1 + 1, min(w, x2))
        y2 = max(y1 + 1, min(h, y2))
        return x1, y1, x2, y2

    def _roi_quality(self, roi_bgr):
        gray = cv.cvtColor(roi_bgr, cv.COLOR_BGR2GRAY)
        sharpness = float(cv.Laplacian(gray, cv.CV_64F).var())
        brightness = float(gray.mean())
        return sharpness, brightness

    def _fg_metrics(self, roi_bgr):
        roi_blur = cv.GaussianBlur(roi_bgr, (5, 5), 0)
        fg = self.bgsub.apply(roi_blur)

        fg = cv.morphologyEx(fg, cv.MORPH_OPEN, self.kernel, iterations=1)
        fg = cv.morphologyEx(fg, cv.MORPH_CLOSE, self.kernel, iterations=2)
        _, fg = cv.threshold(fg, 200, 255, cv.THRESH_BINARY)

        roi_area = float(fg.shape[0] * fg.shape[1])
        fg_ratio = float(cv.countNonZero(fg)) / max(1.0, roi_area)

        contours, _ = cv.findContours(fg, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        max_bbox_area = 0.0
        for c in contours:
            x, y, w, h = cv.boundingRect(c)
            a = float(w * h)
            if a > max_bbox_area:
                max_bbox_area = a

        bbox_ratio = max_bbox_area / max(1.0, roi_area)
        return fg, fg_ratio, bbox_ratio

    def _score_frame(self, roi_bgr, fg_ratio, bbox_ratio):
        gray = cv.cvtColor(roi_bgr, cv.COLOR_BGR2GRAY)
        sharpness = float(cv.Laplacian(gray, cv.CV_64F).var())
        return (fg_ratio * 5.0) + (bbox_ratio * 8.5) + (sharpness / 1800.0)

    def _reset_event(self):
        self.in_event = False
        self.event_frames = 0
        self.best_score = 0.0
        self.best_image = None
        self.sent_entry = False
        self.sent_best = False
        self.empty_streak = 0
        self.present_streak = 0

    def map(self, data):
        image = data.get("image")
        if image is None:
            data["skip_llm"] = True
            return data

        x1, y1, x2, y2 = self._roi(image)
        roi = image[y1:y2, x1:x2]
        if roi.size == 0:
            data["skip_llm"] = True
            return data

        fg, fg_ratio, bbox_ratio = self._fg_metrics(roi)
        sharpness, brightness = self._roi_quality(roi)

        present_raw = (fg_ratio >= self.min_fg_ratio_start) and (bbox_ratio >= self.min_bbox_area_ratio)
        if present_raw:
            self.present_streak += 1
        else:
            self.present_streak = 0

        vehicle_present = self.present_streak >= 2

        if not self.in_event:
            if vehicle_present:
                self.in_event = True
                self.event_frames = 1
                self.best_score = 0.0
                self.best_image = None
                self.sent_entry = False
                self.sent_best = False
                self.empty_streak = 0
                
                data["skip_llm"] = True
                return data
            
            data["skip_llm"] = True
            return data

        self.event_frames += 1

        score = self._score_frame(roi, fg_ratio, bbox_ratio)
        if score > self.best_score:
            self.best_score = score
            self.best_image = image.copy()

        if fg_ratio < self.min_fg_ratio_end:
            self.empty_streak += 1
        else:
            self.empty_streak = 0

        event_ending = (self.empty_streak >= 3) or (self.event_frames >= self.max_event_frames)
        quality_ok = (sharpness >= self.min_sharpness_send) and (brightness >= self.min_brightness_send)

        if (not self.sent_entry) and (self.event_frames >= self.entry_warmup_frames) and quality_ok:
            self.sent_entry = True
            data["skip_llm"] = False
            return data

        preserve_ok = (self.event_frames >= self.force_best_after_frames) and (self.best_image is not None)

        if (not self.sent_best) and preserve_ok and (quality_ok or (self.event_frames >= (self.force_best_after_frames + 4))):
            self.sent_best = True
            data["image"] = self.best_image
            data["skip_llm"] = False
            return data

        if event_ending:
            if (not self.sent_best) and (self.best_image is not None):
                self.sent_best = True
                data["image"] = self.best_image
                data["skip_llm"] = False
                self._reset_event()
                return data

            self._reset_event()
            data["skip_llm"] = True
            return data

        data["skip_llm"] = True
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
                choices = ("RED ABC", "BLACK QRF6J24", "SKIP", "FILTER")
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
                data["car_presence"] = "NO"

            elif split_answer[0] == "SKIPPED": #We are already skipping
                data["car_presence"] = "SKIPPED"

            elif split_answer[0] == "FILTER":
                data["car_presence"] = "YES"
                data["car_color"] = "OTHER"

            else: #Answer is not valid
                data["error"] = True 
                data["error_reason"] = "LLM answered with a single word != from the possible alternatives (skip, skipped or filter)"


        elif len(split_answer) == 2:
            data["car_presence"] = "YES"
            data["car_color"] = split_answer[0] #THIS SHOULD BE BLACK! Otherwise the LLM answer is not valid (if the car is not black, the answer must be "FILTER")
            data["car_plate"] = split_answer[1]

        else: #any other case is an error
            data["error"] = True
            data["error_reason"] = "LLM answer is longer than 2 words"
            
        data["image"] = "" #remove the image as it is not needed

        return data


class PlateFilter(FilterFunction):
    def __init__(self, partial_plate):
        self.partial_plate = partial_plate

    def filter(self, data):
        return True #FilterFunction works with predicates. Return True for values that should be retained 


class MapAddMetrics(MapFunction):
    def map(self, data):

        result = {}

        result["Query"] = "stolen_red_cars_aider_iter2"
        result["LLM"] = data["llm"] 

        result["Error"] = data["error"]
        result["Error_reason"] = data["error_reason"]

        result["Result"] = {"plate": data["car_plate"], "brand":"", "color": data["car_color"]}        
        result["Car Presence"] = data["car_presence"]
        result["Ground Truth"] = data["annotation"]

        result["Sent"] = data["sent"]

        result["Frame Latency"] = time.time() - data["in"]
        result["LLM Latency"] = data["llm_time"]

        return result 
    
     
###########################

from pyflink.common import Configuration
config_flink = Configuration()
config_flink.set_string("python.fn-execution.bundle.size", "1")
config_flink.set_string("python.fn-execution.bundle.time", "100")
env = StreamExecutionEnvironment.get_execution_environment(config_flink)


prompt_extraction = """
Analyze the image and follow these rules: If no car is visible, return the string "skip" and stop. If a car is visible, determine its color and license plate. For color: if the color of the car is red, return the string "red". Otherwise, return the string "filter". For license plate: if any part of it is readable, return it as a string; if not readable, return the string "plate". Output exactly a single final string with both results from the color analysis and license plate analysis, with a single space between them and no punctuation. Do not add any extra text or explanation. Examples of valid outputs (do not copy, take as an example): filter, ABC1234; red, plate; red, SMG.
"""
car_color = "RED"
car_plate_pattern= "ABC"

kafka_source = KafkaSource.builder()\
    .set_bootstrap_servers("localhost:9092")\
    .set_group_id("group_stolen_red_cars_aider_iter2")\
    .set_topics("tollbooth_video")\
    .set_starting_offsets(KafkaOffsetsInitializer.earliest())\
    .set_value_only_deserializer(SimpleStringSchema())\
    .build()

watermark_strategy = WatermarkStrategy.for_monotonous_timestamps().with_timestamp_assigner(lambda event, _ : ujson.loads(event)["timestamp"])

video_stream = env.from_source(kafka_source, watermark_strategy, "Kafka Source")

# DECODE STREAM ###
decoded_video_stream = video_stream.map(MapDecodeStream())

# CV FILTER ###
filtered_stream = decoded_video_stream.map(MapCVFilter())

# SEND FRAME TO LLM ###
llm_answer_extract = filtered_stream.map(MapLLMExtraction(prompt_extraction))

filtered_stream = llm_answer_extract.filter(PlateFilter(car_plate_pattern))

result_stream = filtered_stream.map(MapAddMetrics())

kafka_sink = KafkaSink.builder() \
                      .set_bootstrap_servers("localhost:9092") \
                      .set_record_serializer(KafkaRecordSerializationSchema.builder()
                                                                           .set_topic("stolen_red_cars_aider_iter2")
                                                                           .set_value_serialization_schema(SimpleStringSchema())
                                                                           .build()) \
                      .build()

result_stream.map(lambda x : ujson.dumps(x)).map(lambda x: x, Types.STRING()).sink_to(kafka_sink)

env.execute("stolen_red_cars_aider_iter2")
