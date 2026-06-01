import glob
import logging
import time
import base64
import requests
import random
import datetime
import ujson
from collections import Counter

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
SKIP_AMOUNT = config["system"]["skip_amount"]
SKIP_COUNTDOWN = -1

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
                "actions_left" : decoded_data["actions"][0],
                "actions_right" : decoded_data["actions"][1]
            }, # list[list] : [[Actions Left], [Actions Right]]
            "sent" : decoded_data["sent"],
            "in" : time.time()
        }

class MapRecolorImage(MapFunction):
    
    def map(self, data):

        data["image"] = cv.cvtColor(data["image"], cv.COLOR_BGR2GRAY)
        return data
    
class MapResizeImage(MapFunction):
    def map(self, data):

        data["image"] = cv.resize(data["image"], (int(data["image"].shape[1]*0.5), int(data["image"].shape[0]*0.5)), interpolation=cv.INTER_AREA)
        return data
    
class MapCropImage(MapFunction):
    def map(self, data):
        
        data["image"] = data["image"][int(data["image"].shape[0]*0.3):, :]
        return data

class MapPromptLLM(MapFunction):
    
    def map(self, data):

        global SKIP_AMOUNT
        global SKIP_COUNTDOWN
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

        if SKIP_COUNTDOWN > 0:
            answer = "SKIPPED"
            SKIP_COUNTDOWN -= 1
        
        else:
            if LLM == "Test":
                choices = ["waiting", "setting", "digging", "falling", "spiking", "blocking", "jumping", "moving", "standing"]
                answer = ",".join([choices[i] for i in np.random.randint(9, size=12)])
                
                time.sleep(0.25)
            else:
                answer = prompt_llm(LLM, data["image"],prompt)
            
            SKIP_COUNTDOWN = SKIP_AMOUNT
        
        end = time.time()

        data["llm_time"] = end-start
        data["llm"] = LLM
        data["error"] = False
        data["error_reason"] = ""

        # Check the answer of the LLM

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
            "llm" : value1["llm"],

            "error" : [*value1["error"], *value2["error"]],
            "error_reason" : [*value1["error_reason"], *value2["error_reason"]],
            
            "frames" : value1["frames"] + value2["frames"],
            "skipped_frames" : value1["skipped_frames"] + value2["skipped_frames"],
            "error_frames" : value1["error_frames"] + value2["error_frames"]
        }

class MapAddMetrics(MapFunction):
    def map(self, data):
        
        return {
            "Query": "top_3_actions_logical",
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
    .set_group_id("group_top_3_actions_logical")\
    .set_topics("volleyball_video")\
    .set_starting_offsets(KafkaOffsetsInitializer.earliest())\
    .set_value_only_deserializer(SimpleStringSchema())\
    .build()

watermark_strategy = WatermarkStrategy.for_bounded_out_of_orderness(Duration.of_seconds(0)).with_timestamp_assigner(lambda event, _ : ujson.loads(event)["timestamp"])

video_stream = env.from_source(kafka_source, watermark_strategy, "Kafka Source")

# DECODE STREAM ###
decoded_video_stream = video_stream.map(MapDecodeStream())

# APPLY CV PIPELINE
reshaped_video_stream = decoded_video_stream.map(MapCropImage()).map(MapResizeImage()).map(MapRecolorImage())
                                            
                                            

# SEND FRAME TO LLM ###
llm_answer_stream = reshaped_video_stream.map(MapPromptLLM())

# MAP-REDUCE ###
reduced_stream = llm_answer_stream.map(MapChangeFormat())\
                                .window_all(TumblingEventTimeWindows.of(Time.seconds(WINDOW_SIZE)))\
                                .reduce(ReduceWindowResults())

result_stream = reduced_stream.map(MapAddMetrics())

kafka_sink = KafkaSink.builder() \
                      .set_bootstrap_servers("localhost:9092") \
                      .set_record_serializer(KafkaRecordSerializationSchema.builder()
                                                                           .set_topic("top_3_actions_logical")
                                                                           .set_value_serialization_schema(SimpleStringSchema())
                                                                           .build()) \
                      .build()

result_stream.map(lambda x : ujson.dumps(x)).map(lambda x: x, Types.STRING()).sink_to(kafka_sink)

env.execute("top_3_actions_logical")

