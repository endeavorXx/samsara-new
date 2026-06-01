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
        from collections import deque
        self.prev_gray = None
        self.prev_roi = None

        self.frame_idx = 0
        self.last_llm_frame_idx = -10**9

        self.net_y = None
        self.net_conf = 0.0

        self.motion_ema = None
        self.edge_ema = None

        self.activity_hist = deque(maxlen=10)
        self.state = "CALM"
        self.state_ttl = 0

    def _to_gray_small(self, image):
        h, w = image.shape[:2]
        target_w = 320 if w >= 320 else w
        target_h = int(h * (target_w / float(w))) if w else h
        small = cv.resize(image, (target_w, max(1, target_h)), interpolation=cv.INTER_AREA)
        gray = cv.cvtColor(small, cv.COLOR_BGR2GRAY)
        return gray

    def _estimate_camera_motion(self, prev_gray, gray):
        h, w = gray.shape[:2]
        if h < 40 or w < 40:
            return 0.0

        step = 32
        xs = np.arange(step // 2, w, step, dtype=np.int32)
        ys = np.arange(step // 2, h, step, dtype=np.int32)
        if xs.size == 0 or ys.size == 0:
            return 0.0

        grid = np.array([(x, y) for y in ys for x in xs], dtype=np.float32).reshape(-1, 1, 2)
        next_pts, status, _err = cv.calcOpticalFlowPyrLK(
            prev_gray, gray, grid, None,
            winSize=(21, 21), maxLevel=2,
            criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 20, 0.03),
        )
        if next_pts is None or status is None:
            return 0.0

        good = status.reshape(-1) == 1
        if not np.any(good):
            return 0.0

        flow = (next_pts[good, 0, :] - grid[good, 0, :])
        mags = np.sqrt((flow[:, 0] ** 2) + (flow[:, 1] ** 2))
        return float(np.median(mags)) if mags.size else 0.0

    def _update_net_y(self, gray):
        h, w = gray.shape[:2]
        if h < 60 or w < 120:
            return

        blur = cv.GaussianBlur(gray, (5, 5), 0)
        edges = cv.Canny(blur, 60, 150, apertureSize=3)

        min_line_len = int(0.35 * w)
        lines = cv.HoughLinesP(
            edges, rho=1, theta=np.pi / 180.0, threshold=60,
            minLineLength=max(30, min_line_len), maxLineGap=10,
        )
        if lines is None:
            self.net_conf *= 0.92
            return

        cand = []
        for x1, y1, x2, y2 in lines[:, 0, :]:
            dx = x2 - x1
            dy = y2 - y1
            if dx == 0:
                continue
            slope = abs(dy / float(dx))
            if slope > 0.15:
                continue
            length = (dx * dx + dy * dy) ** 0.5
            y = 0.5 * (y1 + y2)
            mid_bias = 1.0 - min(1.0, abs(y - 0.5 * h) / (0.5 * h))
            score = float(length) * (0.6 + 0.4 * mid_bias)
            cand.append((score, y))

        if not cand:
            self.net_conf *= 0.92
            return

        cand.sort(key=lambda t: t[0], reverse=True)
        best_score, best_y = cand[0]

        conf = min(1.0, best_score / float(w))
        if self.net_y is None:
            self.net_y = float(best_y)
            self.net_conf = conf
        else:
            alpha = 0.25
            self.net_y = (1 - alpha) * self.net_y + alpha * float(best_y)
            self.net_conf = max(self.net_conf * 0.85, conf)

    def _compute_activity(self, prev_roi, roi):
        diff = cv.absdiff(roi, prev_roi)
        motion = float(np.mean(diff))

        sobelx = cv.Sobel(roi, cv.CV_16S, 1, 0, ksize=3)
        absx = cv.convertScaleAbs(sobelx)
        edge = float(np.mean(absx))
        return motion, edge

    def map(self, data):
        self.frame_idx += 1

        image = data.get("image")
        if image is None:
            data["skip_llm"] = True
            return data

        gray = self._to_gray_small(image)
        self._update_net_y(gray)
        h, w = gray.shape[:2]

        net_ok = (self.net_y is not None) and (self.net_conf >= 0.42)
        if net_ok:
            y = int(self.net_y)
            band = int(0.20 * h)
            y1 = max(0, y - band)
            y2 = min(h, y + band)
        else:
            y1 = int(0.33 * h)
            y2 = int(0.67 * h)

        x1 = int(0.12 * w)
        x2 = int(0.88 * w)

        roi = gray[y1:y2, x1:x2]

        if self.prev_gray is None or self.prev_roi is None:
            self.prev_gray = gray
            self.prev_roi = roi
            data["skip_llm"] = False
            self.last_llm_frame_idx = self.frame_idx
            self.state = "CALM"
            self.state_ttl = 0
            return data

        cam_motion = self._estimate_camera_motion(self.prev_gray, gray)
        motion, edge = self._compute_activity(self.prev_roi, roi)

        def ema(prev, val, alpha):
            return val if prev is None else (1 - alpha) * prev + alpha * val

        self.motion_ema = ema(self.motion_ema, motion, 0.08)
        self.edge_ema = ema(self.edge_ema, edge, 0.08)

        base_m = (self.motion_ema if self.motion_ema is not None else motion)
        base_e = (self.edge_ema if self.edge_ema is not None else edge)
        motion_thr = max(7.5, 2.1 * base_m)
        edge_thr = max(9.5, 1.9 * base_e)

        high_activity = (motion > motion_thr and edge > edge_thr)
        self.activity_hist.append(1 if high_activity else 0)
        recent_hits = int(sum(self.activity_hist))

        if cam_motion > 3.0:
            send = (self.frame_idx - self.last_llm_frame_idx) >= 16
            data["skip_llm"] = not send
            if send:
                self.last_llm_frame_idx = self.frame_idx
                self.state = "CALM"
                self.state_ttl = 0
            self.prev_gray = gray
            self.prev_roi = roi
            return data

        send = False
        if self.state == "CALM":
            if net_ok and recent_hits >= 2:
                self.state = "CANDIDATE"
                self.state_ttl = 3
            send = (self.frame_idx - self.last_llm_frame_idx) >= 22
        elif self.state == "CANDIDATE":
            self.state_ttl -= 1
            if recent_hits >= 3:
                self.state = "BURST"
                self.state_ttl = 4
                send = True
            elif self.state_ttl <= 0:
                self.state = "CALM"
                self.state_ttl = 0
                send = (self.frame_idx - self.last_llm_frame_idx) >= 22
            else:
                send = False
        else:
            self.state_ttl -= 1
            send = True
            if self.state_ttl <= 0:
                self.state = "CALM"
                self.state_ttl = 0

        data["skip_llm"] = not send
        if send:
            self.last_llm_frame_idx = self.frame_idx

        self.prev_gray = gray
        self.prev_roi = roi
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
        
        prompt = """Analyze the following image from a volleyball game. 
        Is the ball currently visible? If not, return the string SKIP. 
        If the ball is visible, check if any of the two teams is currently spiking. If yes, return the string YES. Else return the string NO. 
        For your answer, do not consider substitutes, referees or coaches. 
        If you cannot give an answer return the string NO. 
        Do not provide any text or any explanation, just the final answer in the correct format!"""

        start = time.time()

        if data.get("skip_llm", False):
            answer = "SKIPPED"
        else:
            if LLM == "Test":
                choices = ("YES", "NO", "SKIP")
                answer = choices[np.random.randint(len(choices), size=1)[0]]
                time.sleep(0.25)
            else:
                answer = prompt_llm(LLM, data["image"], prompt)
        
        end = time.time()

        data["llm_time"] = end-start
        data["llm"] = "NO CALL" if answer == "SKIPPED" else LLM
        data["error"] = False
        data["error_reason"] = ""

        if answer not in ["SKIP", "SKIPPED"]:
            if answer.upper().strip() not in ["YES", "NO"]:
                data["error"] = True
                data["error_reason"] = f"LLM answer is of unknown format: {answer}"
                data["result"] = 0
            else:
                data["result"] = int(answer.upper().strip() == "YES")
        else:
            data["result"] = answer
            
        data["image"] = ""
        return data

class MapAddMetrics(MapFunction):
    def map(self, data):
        return {
            "Query": "spiking_notification_aider_iter2",
            "LLM": data["llm"], 
            "Error": data["error"],
            "Error Reason": data["error_reason"],
            "Result": data["result"],
            "Ground Truth": int("spiking" in data["annotation"]["actions_left"] or "spiking" in data["annotation"]["actions_right"]),
            "Frame Latency" : time.time() - data["in"],
            "LLM Latency": data["llm_time"]
        }
    
###########################

env = StreamExecutionEnvironment.get_execution_environment()

kafka_source = KafkaSource.builder()\
    .set_bootstrap_servers("localhost:9092")\
    .set_group_id("group_spiking_notification_aider_iter2")\
    .set_topics("volleyball_video")\
    .set_starting_offsets(KafkaOffsetsInitializer.earliest())\
    .set_value_only_deserializer(SimpleStringSchema())\
    .build()

watermark_strategy = WatermarkStrategy.for_bounded_out_of_orderness(Duration.of_seconds(0)).with_timestamp_assigner(lambda event, _ : ujson.loads(event)["timestamp"])

video_stream = env.from_source(kafka_source, watermark_strategy, "Kafka Source")

decoded_video_stream = video_stream.map(MapDecodeStream())

filtered_stream = decoded_video_stream.map(MapCVFilter())
reshaped_video_stream = filtered_stream.map(MapResizeImage()).map(MapRecolorImage())

llm_answer_stream = reshaped_video_stream.map(MapPromptLLM())

result_stream = llm_answer_stream.map(MapAddMetrics())

kafka_sink = KafkaSink.builder() \
                      .set_bootstrap_servers("localhost:9092") \
                      .set_record_serializer(KafkaRecordSerializationSchema.builder()
                                                                           .set_topic("spiking_notification_aider_iter2")
                                                                           .set_value_serialization_schema(SimpleStringSchema())
                                                                           .build()) \
                      .build()

result_stream.map(lambda x : ujson.dumps(x)).map(lambda x: x, Types.STRING()).sink_to(kafka_sink)

env.execute("spiking_notification_aider_iter2")
