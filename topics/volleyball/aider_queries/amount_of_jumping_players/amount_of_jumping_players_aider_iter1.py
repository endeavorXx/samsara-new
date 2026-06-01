import glob
import logging
import time
import base64
import requests
import random
import datetime
import ujson
from collections import Counter
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')))

import numpy as np
import cv2 as cv

from pyflink.common import Encoder, Types, Time, WatermarkStrategy, Duration
from pyflink.common.serialization import SimpleStringSchema, DeserializationSchema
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
LLM = config["LLM"]

### MAP FUNCTIONS #########

class MapDecodeStream(MapFunction):
    def map(self, encoded_data):
        decoded_data = ujson.loads(encoded_data)
        
        decoded_image = base64.b64decode(decoded_data["frame"])
        np_data = np.frombuffer(decoded_image, np.uint8)
        image = cv.imdecode(np_data, cv.IMREAD_UNCHANGED)

        return {
            "image" : image,
            "frame_id": decoded_data["frame_id"],
            "annotation" : {
                "actions_left" : decoded_data["actions"][0],
                "actions_right" : decoded_data["actions"][1]
            },
            "sent" : decoded_data["sent"],
            "in" : time.time()
        }

class MapCVFilter(MapFunction):
    def open(self, runtime_context):
        self.hog = cv.HOGDescriptor()
        self.hog.setSVMDetector(cv.HOGDescriptor_getDefaultPeopleDetector())

        self.prev_roi_gray = None
        self.frame_idx = 0
        self.last_llm_frame = -10_000
        self.last_people_count = None
        self.last_score = 0.0

        self._roi_cache = None

    def _court_roi(self, image):
        h, w = image.shape[:2]
        if self._roi_cache is not None and self._roi_cache[0] == w and self._roi_cache[1] == h:
            _, _, x0, y0, x1, y1 = self._roi_cache
            return x0, y0, x1, y1

        x0 = 0
        x1 = w
        y0 = int(0.25 * h)
        y1 = int(0.98 * h)
        self._roi_cache = (w, h, x0, y0, x1, y1)
        return x0, y0, x1, y1

    def _detect_people_count(self, roi_bgr):
        target_w = 640
        h, w = roi_bgr.shape[:2]
        if w > target_w:
            scale = target_w / float(w)
            roi_bgr = cv.resize(roi_bgr, (int(w * scale), int(h * scale)), interpolation=cv.INTER_AREA)
        else:
            scale = 1.0

        gray = cv.cvtColor(roi_bgr, cv.COLOR_BGR2GRAY)
        gray = cv.equalizeHist(gray)

        rects, weights = self.hog.detectMultiScale(
            gray, winStride=(8, 8), padding=(8, 8), scale=1.05
        )

        count = 0
        for wgt in weights:
            if float(wgt) >= 0.35:
                count += 1

        return count, gray, scale

    def _vertical_motion_score(self, prev_gray, gray):
        flow = cv.calcOpticalFlowFarneback(
            prev_gray, gray, None,
            pyr_scale=0.5, levels=2, winsize=15,
            iterations=2, poly_n=5, poly_sigma=1.1, flags=0
        )
        vy = flow[..., 1]
        score = float(np.mean(np.abs(vy)))
        return score

    def map(self, data):
        self.frame_idx += 1

        image = data.get("image")
        if image is None:
            data["skip_llm"] = True
            return data

        x0, y0, x1, y1 = self._court_roi(image)
        roi = image[y0:y1, x0:x1]
        if roi.size == 0:
            data["skip_llm"] = True
            return data

        people_count, roi_gray, _ = self._detect_people_count(roi)

        motion_score = 0.0
        if self.prev_roi_gray is not None and self.prev_roi_gray.shape == roi_gray.shape:
            motion_score = self._vertical_motion_score(self.prev_roi_gray, roi_gray)
        self.prev_roi_gray = roi_gray

        refresh_interval = 30
        if (self.frame_idx - self.last_llm_frame) >= refresh_interval:
            data["skip_llm"] = False
            self.last_llm_frame = self.frame_idx
            self.last_people_count = people_count
            self.last_score = motion_score
            return data

        if self.last_people_count is None:
            data["skip_llm"] = False
            self.last_llm_frame = self.frame_idx
            self.last_people_count = people_count
            self.last_score = motion_score
            return data

        count_delta = abs(int(people_count) - int(self.last_people_count))
        if count_delta >= 2:
            data["skip_llm"] = False
            self.last_llm_frame = self.frame_idx
            self.last_people_count = people_count
            self.last_score = motion_score
            return data

        adaptive = max(0.35, self.last_score * 1.8)
        debounce = 6
        if motion_score >= adaptive and (self.frame_idx - self.last_llm_frame) >= debounce:
            data["skip_llm"] = False
            self.last_llm_frame = self.frame_idx
            self.last_people_count = people_count
            self.last_score = motion_score
            return data

        data["skip_llm"] = True
        self.last_people_count = people_count
        self.last_score = motion_score
        return data

class MapCropImage(MapFunction):
    def map(self, data):
        if not data.get("skip_llm", False):
            data["image"] = data["image"][int(data["image"].shape[0]*0.3):, :]
        return data

class MapRecolorImage(MapFunction):
    def map(self, data):
        if not data.get("skip_llm", False):
            data["image"] = cv.cvtColor(data["image"], cv.COLOR_BGR2GRAY)
        return data

class MapResizeImage(MapFunction):
    def map(self, data):
        if not data.get("skip_llm", False):
            data["image"] = cv.resize(data["image"], (int(data["image"].shape[1]*0.5), int(data["image"].shape[0]*0.5)), interpolation=cv.INTER_AREA)
        return data

class MapPromptLLM(MapFunction):
    def map(self, data):
        global LLM
        
        prompt = """Analyze the following image from a volleyball game. Return the amount of players that are currently jumping. The answer should only contain the integer value of the jumping players. For your answer, do not consider substitutes, referees or coaches. Remember that there are only 12 players on the field, thus your answer cannot be higher. If there are no jumping players in the frame, return the string SKIP. If you cannot give an answer return the integer zero. Do not provide any text or any explanation, just the final answer in the correct format!"""

        start = time.time()

        if data.get("skip_llm", False):
            answer = "SKIPPED"
        else:
            if LLM == "Test":
                answer = np.random.randint(14, size=1)[0]
                answer = str(answer) if answer != 13 else "SKIP"
                time.sleep(0.25)
            else:
                answer = prompt_llm(LLM, data["image"], prompt)
        
        end = time.time()

        data["llm_time"] = end-start
        data["llm"] = "NO CALL" if answer == "SKIPPED" else LLM
        data["error"] = False
        data["error_reason"] = ""

        if answer not in ["SKIP", "SKIPPED"]:
            if not str(answer).lower().strip().isdigit():
                data["error"] = True
                data["error_reason"] = f"LLM answer is not an integer: {answer}"
                data["result"] = 0
            elif int(str(answer).lower().strip()) > 12:
                data["error"] = True
                data["error_reason"] = f"LLM answer is larger than 12: {answer}"
                data["result"] = 0
            else:
                data["result"] = int(str(answer).lower().strip())
        else:
            data["result"] = answer
            
        data["image"] = ""
        return data

class MapChangeFormat(MapFunction):
    def map(self, data):
        data["frames"] = int(data["result"] not in ["SKIP", "SKIPPED"] and not data["error"])
        data["skipped_frames"] = int(data["result"] in ["SKIP", "SKIPPED"])
        data["error_frames"] = int(data["error"])

        data["result"] = data["result"] if data["result"] not in ["SKIP", "SKIPPED"] else 0
        data["annotation"] = sum([1 if a in ["jumping", "spiking", "blocking"] else 0 for a in data["annotation"]["actions_left"]]) + sum([1 if a in ["jumping", "spiking", "blocking"] else 0 for a in data["annotation"]["actions_right"]])

        data["in_first"] = data["in"]
        data["in_last"] = data["in"]
        
        data["llm_time"] = [data["llm_time"]]
        data["error"] = [data["error"]]
        data["error_reason"] = [data["error_reason"]]

        return data

class ReduceWindowResults(ReduceFunction):
    def reduce(self, value1, value2):
        return {
            "result" : value1["result"] + value2["result"],
            "annotation" : value1["annotation"] + value2["annotation"],
            "in_first" : min(value1["in_first"], value2["in_first"]),
            "in_last" : max(value1["in_last"], value2["in_last"]),
            "llm_time" : [*value1["llm_time"], *value2["llm_time"]],
            "llm" : value1["llm"] if value1["llm"] != "NO CALL" else value2["llm"],
            "error" : [*value1["error"], *value2["error"]],
            "error_reason" : [*value1["error_reason"], *value2["error_reason"]],
            "frames" : value1["frames"] + value2["frames"],
            "skipped_frames" : value1["skipped_frames"] + value2["skipped_frames"],
            "error_frames" : value1["error_frames"] + value2["error_frames"]
        }

class MapAddMetrics(MapFunction):
    def map(self, data):
        return {
            "Query": "amount_of_jumping_players_aider_iter1",
            "LLM": data["llm"], 
            "Error": data["error"],
            "Error Reason": data["error_reason"],
            "Result": data["result"],
            "Ground Truth": data["annotation"],
            "Frame Latency" : time.time() - data["in_last"],
            "LLM Latency": np.mean(data["llm_time"]),
            "Processed Frames": data["frames"],
            "Error Frames": data["error_frames"],
            "Skipped Frames": data["skipped_frames"],
            "Expected Frames": FPS * WINDOW_SIZE
        }

###########################

env = StreamExecutionEnvironment.get_execution_environment()

kafka_source = KafkaSource.builder()\
    .set_bootstrap_servers("localhost:9092")\
    .set_group_id("group_amount_of_jumping_players_aider_iter1")\
    .set_topics("volleyball_video")\
    .set_starting_offsets(KafkaOffsetsInitializer.earliest())\
    .set_value_only_deserializer(SimpleStringSchema())\
    .build()

watermark_strategy = WatermarkStrategy.for_bounded_out_of_orderness(Duration.of_seconds(0)).with_timestamp_assigner(lambda event, _ : ujson.loads(event)["timestamp"])

video_stream = env.from_source(kafka_source, watermark_strategy, "Kafka Source")

decoded_video_stream = video_stream.map(MapDecodeStream())

filtered_stream = decoded_video_stream.map(MapCVFilter())

reshaped_video_stream = filtered_stream.map(MapCropImage())\
                                       .map(MapResizeImage())\
                                       .map(MapRecolorImage())

llm_answer_stream = reshaped_video_stream.map(MapPromptLLM())

reduced_stream = llm_answer_stream.map(MapChangeFormat())\
                                .window_all(TumblingEventTimeWindows.of(Time.seconds(WINDOW_SIZE)))\
                                .reduce(ReduceWindowResults())

result_stream = reduced_stream.map(MapAddMetrics())

kafka_sink = KafkaSink.builder() \
                      .set_bootstrap_servers("localhost:9092") \
                      .set_record_serializer(KafkaRecordSerializationSchema.builder()
                                                                           .set_topic("amount_of_jumping_players_aider_iter1")
                                                                           .set_value_serialization_schema(SimpleStringSchema())
                                                                           .build()) \
                      .build()

result_stream.map(lambda x : ujson.dumps(x)).map(lambda x: x, Types.STRING()).sink_to(kafka_sink)

env.execute("amount_of_jumping_players_aider_iter1")
