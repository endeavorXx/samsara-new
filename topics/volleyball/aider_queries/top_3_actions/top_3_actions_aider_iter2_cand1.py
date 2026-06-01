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
        self.scale_w = 288
        self.bg = cv.createBackgroundSubtractorMOG2(history=300, varThreshold=40, detectShadows=False)

        self.prev_gray_small = None
        self.ema_score = None
        self.ema_alpha = 0.045

        self.in_burst = False
        self.burst_cooldown = 0
        self.cooldown_frames = 10

        self.frame_idx = 0
        self.last_llm_frame = -10_000

        self.peak_window = 7
        self.score_window = []

        self.heartbeat_frames = 70
        self.min_laplacian_var = 45.0
        self.min_fg_area_to_trigger = 0.004
        self.min_obj_count_to_trigger = 2

    def _resize_keep_aspect(self, img, target_w):
        h, w = img.shape[:2]
        if w <= 0 or h <= 0:
            return img
        if w == target_w:
            return img
        scale = float(target_w) / float(w)
        target_h = max(1, int(h * scale))
        return cv.resize(img, (target_w, target_h), interpolation=cv.INTER_AREA)

    def _court_roi(self, img):
        h, w = img.shape[:2]
        if h == 0 or w == 0:
            return img
        y1 = int(h * 0.18)
        y2 = int(h * 0.95)
        x1 = int(w * 0.08)
        x2 = int(w * 0.92)
        return img[y1:y2, x1:x2]

    def _motion_energy(self, gray_small):
        if self.prev_gray_small is None:
            self.prev_gray_small = gray_small
            return 0.0

        g1 = cv.GaussianBlur(self.prev_gray_small, (5, 5), 0)
        g2 = cv.GaussianBlur(gray_small, (5, 5), 0)
        diff = cv.absdiff(g2, g1)

        _, t10 = cv.threshold(diff, 10, 255, cv.THRESH_BINARY)
        _, t25 = cv.threshold(diff, 25, 255, cv.THRESH_BINARY)

        a10 = float(cv.countNonZero(t10)) / float(t10.size)
        a25 = float(cv.countNonZero(t25)) / float(t25.size)

        self.prev_gray_small = gray_small
        return 0.7 * a25 + 0.3 * a10

    def _fg_stats(self, bgr_small):
        fg = self.bg.apply(bgr_small)
        fg = cv.medianBlur(fg, 5)
        fg = cv.morphologyEx(fg, cv.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)

        num_labels, _, stats, _ = cv.connectedComponentsWithStats(fg, connectivity=8)

        obj_count = 0
        area_sum = 0
        for i in range(1, num_labels):
            area = int(stats[i, cv.CC_STAT_AREA])
            if area >= 90:
                obj_count += 1
                area_sum += area

        area_ratio = float(area_sum) / float(fg.size)
        return obj_count, area_ratio, fg

    def _sharpness(self, gray_small):
        lap = cv.Laplacian(gray_small, cv.CV_64F)
        return float(lap.var())

    def map(self, data):
        self.frame_idx += 1

        image = data.get("image")
        if image is None:
            data["skip_llm"] = True
            return data

        roi = self._court_roi(image)
        small = self._resize_keep_aspect(roi, self.scale_w)
        gray_small = cv.cvtColor(small, cv.COLOR_BGR2GRAY)

        motion = self._motion_energy(gray_small)
        obj_count, fg_area, fg_mask = self._fg_stats(small)
        sharp = self._sharpness(gray_small)

        score = (2.4 * motion) + (1.8 * fg_area) + (0.018 * min(obj_count, 12))

        if self.ema_score is None:
            self.ema_score = score
        else:
            self.ema_score = (1.0 - self.ema_alpha) * self.ema_score + self.ema_alpha * score

        start_th = max(0.03, self.ema_score + 0.055)
        end_th = max(0.02, self.ema_score + 0.025)

        structure_ok = (fg_area >= self.min_fg_area_to_trigger) and (obj_count >= self.min_obj_count_to_trigger)
        sharp_ok = sharp >= self.min_laplacian_var

        if not self.in_burst:
            if score >= start_th and structure_ok and sharp_ok:
                self.in_burst = True
                self.score_window = []
        else:
            if score <= end_th or (not sharp_ok and (self.frame_idx - self.last_llm_frame) < (self.heartbeat_frames // 2)):
                self.in_burst = False
                self.score_window = []

        if self.in_burst:
            self.score_window.append(score)
            if len(self.score_window) > self.peak_window:
                self.score_window.pop(0)

        if self.burst_cooldown > 0:
            self.burst_cooldown -= 1

        heartbeat_due = (self.frame_idx - self.last_llm_frame) >= self.heartbeat_frames
        blurry = not sharp_ok

        should_call = False

        if heartbeat_due and sharp_ok and structure_ok:
            should_call = True
        elif self.in_burst and self.burst_cooldown == 0 and sharp_ok and structure_ok:
            if self.score_window and score >= max(self.score_window) and score >= (self.ema_score + 0.03):
                should_call = True

        if heartbeat_due and blurry and self.burst_cooldown == 0 and structure_ok and score >= (self.ema_score + 0.04):
            should_call = True

        if should_call:
            data["skip_llm"] = False
            self.last_llm_frame = self.frame_idx
            self.burst_cooldown = self.cooldown_frames
        else:
            data["skip_llm"] = True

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
        
        prompt = """
            Analyze the following image from a volleyball game.
            Go through the frame from left to right and assign each player involved in the game to only one of the following actions: waiting, setting, digging, falling, spiking, blocking, jumping, moving, standing. 
            The final answer should only contain the actions assigned to the players separated by a comma. 
            For your answer, do not consider substitutes, referees or coaches. 
            Remember that there are only 12 players on the field, thus your answer cannot contain more than 12 entries. 
            Do not provide any text or any explanation, just the final answer in the correct format!
        """

        start = time.time()

        if data.get("skip_llm", False):
            answer = "SKIPPED"
        else:
            if LLM == "Test":
                choices = ["waiting", "setting", "digging", "falling", "spiking", "blocking", "jumping", "moving", "standing"]
                answer = ",".join([choices[i] for i in np.random.randint(9, size=12)])
                time.sleep(0.25)
            else:
                answer = prompt_llm(LLM, data["image"], prompt)
        
        end = time.time()

        data["llm_time"] = end-start
        data["llm"] = "NO CALL" if answer == "SKIPPED" else LLM
        data["error"] = False
        data["error_reason"] = ""

        if answer not in ["SKIP", "SKIPPED"]:
            choices = ["waiting", "setting", "digging", "falling", "spiking", "blocking", "jumping", "moving", "standing"]
            if any([a.lower().strip() not in choices for a in answer.strip().split(",")]):
                data["error"] = True
                data["error_reason"] = f"Unknown LLM answer format: {answer}"
                data["result"] = ""
            else:
                data["result"] = answer.lower().strip()
        else:
            data["result"] = answer
            
        data["image"] = ""

        return data

class MapChangeFormat(MapFunction):
    def map(self, data):
        actions = ["waiting", "setting", "digging", "falling", "spiking", "blocking", "jumping", "moving", "standing"]
        annotation = ",".join([",".join(data["annotation"]["actions_left"]),",".join(data["annotation"]["actions_right"])])

        data["frames"] = int(data["result"] not in ["SKIP", "SKIPPED"] and not data["error"])
        data["skipped_frames"] = int(data["result"] in ["SKIP", "SKIPPED"])
        data["error_frames"] = int(data["error"])

        if data["result"] in ["SKIP", "SKIPPED"] or data["error"]:
            data["result"] = {a: 0 for a in actions}
        else:
            data["result"] = {a: data["result"].count(a) for a in actions}
            
        data["annotation"] = {a: annotation.count(a) for a in actions}

        data["in_first"] = data["in"]
        data["in_last"] = data["in"]
        
        data["llm_time"] = [data["llm_time"]]
        data["error"] = [data["error"]]
        data["error_reason"] = [data["error_reason"]]

        return data

class ReduceWindowResults(ReduceFunction):
    def reduce(self, value1, value2):
        actions = ["waiting", "setting", "digging", "falling", "spiking", "blocking", "jumping", "moving", "standing"]

        return {
            "result" : {a: value1["result"][a]+value2["result"][a] for a in actions},
            "annotation" : {a: value1["annotation"][a]+value2["annotation"][a] for a in actions},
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
            "Query": "top_3_actions_aider_iter2_cand1",
            "LLM": data["llm"], 
            "Error": data["error"],
            "Error Reason": data["error_reason"],
            "Result": Counter(data["result"]).most_common(3),
            "Ground Truth": Counter(data["annotation"]).most_common(3),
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
    .set_group_id("group_top_3_actions_aider_iter2_cand1")\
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
                                                                           .set_topic("top_3_actions_aider_iter2_cand1")
                                                                           .set_value_serialization_schema(SimpleStringSchema())
                                                                           .build()) \
                      .build()

result_stream.map(lambda x : ujson.dumps(x)).map(lambda x: x, Types.STRING()).sink_to(kafka_sink)

env.execute("top_3_actions_aider_iter2_cand1")
