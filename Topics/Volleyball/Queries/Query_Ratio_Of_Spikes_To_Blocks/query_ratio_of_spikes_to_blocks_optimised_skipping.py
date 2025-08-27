import glob
import logging
import time
import base64
import requests
import random
import datetime
import ujson
import re
from collections import Counter

import numpy as np
import cv2 as cv

from pyflink.common import Encoder, Types, Time, WatermarkStrategy, Duration
from pyflink.common.serialization import SimpleStringSchema, DeserializationSchema
from pyflink.common.watermark_strategy import TimestampAssigner

from pyflink.datastream import StreamExecutionEnvironment
from pyflink.datastream.connectors.file_system import FileSource, StreamFormat, FileSink, OutputFileConfig, RollingPolicy
from pyflink.datastream.connectors.kafka import FlinkKafkaConsumer, KafkaSink, KafkaRecordSerializationSchema, KafkaSource
from pyflink.datastream.functions import MapFunction, ReduceFunction, ProcessWindowFunction, ProcessAllWindowFunction, FilterFunction, ProcessFunction
from pyflink.datastream.window import TumblingEventTimeWindows, TumblingProcessingTimeWindows

from llm_call import prompt_llm

with open('/tmp/config.json') as f:
    config = ujson.load(f)

FPS = config["System"]["input_fps"]
WINDOW_SIZE = config["System"]["window_size"]
SKIP_AMOUNT = config["System"]["skip_amount"]
SKIP_COUNTDOWN = -1

LLM = config["LLM"]["model_name"]
LLM_VERSION = config["LLM"]["model_version"]

### MAP FUNCTIONS #########

class MapDecodeStream(MapFunction):
    
    def map(self, encoded_data):

        start = time.time()
        
        decoded_data = ujson.loads(encoded_data)
        
        # Decode the image  
        decoded_image = base64.b64decode(decoded_data["frame"])
        np_data = np.fromstring(decoded_image,np.uint8)
        image = cv.imdecode(np_data, cv.IMREAD_UNCHANGED)

        end = time.time()

        return {
            "image" : image,
            "annotation" : decoded_data["actions"], # list[list] : [[Actions Left], [Actions Right]]
            "in" : time.time(),
            "operator_times" : [end-start]
        }

class MapRecolorImage(MapFunction):
    
    def map(self, data):
        start = time.time()

        image = data["image"]
        recolored_image = cv.cvtColor(image, cv.COLOR_BGR2GRAY)

        end = time.time()

        data["operator_times"].append(end-start)

        return {
            "image" : recolored_image,
            "annotation" : data["annotation"],
            "in" : data["in"],
            "operator_times" : data["operator_times"]
        }
    
class MapResizeImage(MapFunction):
    def map(self, data):
        start = time.time()
        
        image = data["image"]
        resized_image = cv.resize(image, (int(image.shape[1]*0.5), int(image.shape[0]*0.5)), interpolation=cv.INTER_AREA)

        end = time.time()
        data["operator_times"].append(end-start)

        return {
            "image" : resized_image,
            "annotation" : data["annotation"],
            "in" : data["in"],
            "operator_times" : data["operator_times"]
        }
    
class MapCropImage(MapFunction):
    def map(self, data):
        start = time.time()
        
        image = data["image"]
        cropped_image = image[int(image.shape[0]*0.3):, :]

        end = time.time()
        data["operator_times"].append(end-start)

        return {
            "image" : cropped_image,
            "annotation" : data["annotation"],
            "in" : data["in"],
            "operator_times" : data["operator_times"]
        }

class MapPromptLLM(MapFunction):
    
    def map(self, data):

        global SKIP_AMOUNT
        global SKIP_COUNTDOWN
        global LLM
        
        prompt = """
            This image is a frame from a volleyball game. Is any of the two teams currently spiking? If yes is the opponent team blocking? Return two numbers (0 or 1) where the first one represents whether a team is spiking and the second one represents whether the opponents are blocking. Separate these numbers with a comma only (e.g. 1,0). If no team is spiking return the string SKIP.

            Do not provide any text or any explanation, just the final answer in the correct format!
        """

        start = time.time()

        if SKIP_COUNTDOWN > 0:
            answer = "SKIPPED"
            SKIP_COUNTDOWN -= 1
        
        else:
            if LLM == "Test" and LLM_VERSION == "Random":
                choices = ("(0,0)", "(0,1)", "(1,0)", "(1,1)", "SKIP")
                answer = choices[np.random.randint(len(choices), size=1)[0]]
                time.sleep(0.25)
            else:
                answer = prompt_llm((LLM + "-" + LLM_VERSION).lower(), data["image"],prompt)
                
            if answer.strip().upper() == "SKIP":
                SKIP_COUNTDOWN = SKIP_AMOUNT
        
        end = time.time()

        return {
            "result" : answer,
            "annotation" : data["annotation"],
            "in" : data["in"],
            "llm_time" : end-start,
            "llm" : (LLM + "-" + LLM_VERSION).lower(),
            "operator_times" : data["operator_times"]
        }

class FilterNotSkipped(FilterFunction):
    def filter(self, data):
        return data["result"].upper() not in ["SKIPPED", "SKIP"]

class MapChangeFormat(MapFunction):
    def map(self, data):
        start = time.time()

        result = (0,0)
        annotation = (0,0)

        

        if re.match(r'^\s*[01]\s*,\s*[01]\s*$', data["result"]):
            result = (int(data["result"].strip().split(",")[0]), int(data["result"].strip().split(",")[1]))

        if ("spiking" in data["annotation"][0] and "blocking" in data["annotation"][1]) or \
            ("spiking" in data["annotation"][1] and "blocking" in data["annotation"][0]):
            annotation = (1,1)

        if ("spiking" in data["annotation"][0] and "blocking" not in data["annotation"][1]) or \
            ("spiking" in data["annotation"][1] and "blocking" not in data["annotation"][0]):
            annotation = (1,0)

        end = time.time()
        data["operator_times"].append(end-start)

        return {
            "result" : result,
            "annotation" : annotation,
            "in_first" : data["in"],
            "in_last" : data["in"],
            "llm_time" : [data["llm_time"]],
            "llm" : data["llm"],
            "operator_times" : data["operator_times"],
            "frames" : 1
        }

class ReduceWindowResults(ReduceFunction):

    def reduce(self, value1, value2):
        return {
            "result" : (value1["result"][0] + value2["result"][0], value1["result"][1] + value2["result"][1]),
            "annotation" : (value1["annotation"][0] + value2["annotation"][0], value1["annotation"][1] + value2["annotation"][1]),
            "in_first" : min(value1["in_first"], value2["in_first"]),
            "in_last" : max(value1["in_last"], value2["in_last"]),
            "llm_time" : [*value1["llm_time"], *value2["llm_time"]],
            "llm" : value1["llm"],
            "operator_times" : [value1["operator_times"][i] + value2["operator_times"][i] for i in range(len(value1["operator_times"]))],
            "frames" : value1["frames"] + value2["frames"]
        }

class MapAddMetrics(MapFunction):
    def map(self, data):

        def get_accuracy(predicted_count, ground_truth_count):

            if predicted_count[1] == 0:
                if ground_truth_count[1] == 0:
                    if ground_truth_count[0] == 0:
                        return int(predicted_count[0] == 0)
                    
                    return 1 - (np.abs(ground_truth_count[0] - predicted_count[0]) / ground_truth_count[0])
                
                return 0.0

            predicted_ratio = predicted_count[0] / predicted_count[1]
            expected_ratio = ground_truth_count[0] / ground_truth_count[1]

            return 1 - (np.abs(expected_ratio - predicted_ratio) / expected_ratio)
        
        out = time.time()

        return {
            "Query": "Ratio Of Spikes To Blocks",
            "LLM": data["llm"], 
            
            "Result": data["result"],
            "Ground Truth": data["annotation"],

            "In First": datetime.datetime.fromtimestamp(data["in_first"]).strftime('%H:%M:%S'),
            "In Last": datetime.datetime.fromtimestamp(data["in_last"]).strftime('%H:%M:%S'),

            "Out": datetime.datetime.fromtimestamp(out).strftime('%H:%M:%S'),

            "System Latency" : out - data["in_last"],
            "In-Node Latency" : sum(data["operator_times"])/data["frames"] + np.mean(data["llm_time"]),
            "LLM Latency": np.mean(data["llm_time"]),

            "Frames Processed": data["frames"],
            "Frames Expected": FPS * WINDOW_SIZE,

            "Accuracy": get_accuracy(data["result"], data["annotation"])
        }


###########################

env = StreamExecutionEnvironment.get_execution_environment()

kafka_source = KafkaSource.builder()\
    .set_bootstrap_servers("kafka:9093")\
    .set_group_id("volleyball")\
    .set_topics("volleyball_video")\
    .set_value_only_deserializer(SimpleStringSchema())\
    .build()

watermark_strategy = WatermarkStrategy.for_bounded_out_of_orderness(Duration.of_seconds(0)).with_timestamp_assigner(lambda event, _ : ujson.loads(event)["timestamp"])

video_stream = env.from_source(kafka_source, watermark_strategy, "Kafka Source")

# DECODE STREAM ###
decoded_video_stream = video_stream.map(MapDecodeStream())

# APPLY CV PIPELINE
reshaped_video_stream = decoded_video_stream.map(MapRecolorImage())\
                                            .map(MapCropImage())\
                                            .map(MapResizeImage())

# SEND FRAME TO LLM ###
llm_answer_stream = reshaped_video_stream.map(MapPromptLLM())

# APPLY FILTERS ###
filtered_stream = llm_answer_stream.filter(FilterNotSkipped())

# MAP-REDUCE ###
reduced_stream = filtered_stream.map(MapChangeFormat())\
                                .window_all(TumblingEventTimeWindows.of(Time.seconds(WINDOW_SIZE)))\
                                .reduce(ReduceWindowResults())

result_stream = reduced_stream.map(MapAddMetrics())

kafka_sink = KafkaSink.builder() \
                      .set_bootstrap_servers("kafka:9093") \
                      .set_record_serializer(KafkaRecordSerializationSchema.builder()
                                                                           .set_topic("volleyball_ratio_of_spikes_to_blocks")
                                                                           .set_value_serialization_schema(SimpleStringSchema())
                                                                           .build()) \
                      .build()

result_stream.map(lambda x : ujson.dumps(x)).map(lambda x: x, Types.STRING()).sink_to(kafka_sink)

env.execute("Volleyball - Ratio Of Spikes To Blocks")

