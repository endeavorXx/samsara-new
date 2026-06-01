import glob
import logging
import time
import base64
import requests
import random
import datetime
import ujson
from collections import Counter
from ultralytics import YOLO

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

YOLO_MODEL = YOLO("yolo11n.pt")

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

        if data["image"] != "":
            data["image"] = cv.cvtColor(data["image"], cv.COLOR_BGR2GRAY)
        return data
    
class MapResizeImage(MapFunction):
    def map(self, data):

        if data["image"] != "":
            data["image"] = cv.resize(data["image"], (int(data["image"].shape[1]*0.5), int(data["image"].shape[0]*0.5)), interpolation=cv.INTER_AREA)
        return data
    
class MapCropImage(MapFunction):
    def map(self, data):
        
        if data["image"] != "":
            data["image"] = data["image"][int(data["image"].shape[0]*0.3):, :]
        return data
    

class MapYOLODetection(MapFunction):
    def map(self, data): 

        global YOLO_MODEL #should avoid reloading the model every time
        global SKIP_AMOUNT
        global SKIP_COUNTDOWN
        
        BALL_CLASSES = ["ball", "volleyball"] 
        data["ball_presence"] = "" #Is there a ball in the image?
        

        if SKIP_COUNTDOWN > 0:
            SKIP_COUNTDOWN -= 1
            data["ball_presence"] = "SKIPPED" #We are skipping, but a ball might be there
            data["image"] = "" #We do not need anymore the image

        else: 
            results = YOLO_MODEL(data["image"], verbose=False)            
            result = results[0] # One image processed -> max 1 answer from YOLO

            ball_box = False

            for box in result.boxes:
                class_id = int(box.cls[0])
                label = result.names[class_id]

                if label.lower() in BALL_CLASSES:
                    ball_box = True
                    data["ball_presence"] = "YES"
                    #cv.imwrite(f"{data['frame_id']}.jpg", data['image']) # FOR DEBUG PURPOSES
                    #stop after finding a ball, max 1 per image
                    break 
            
            if ball_box == False: #we did not detect a car            
                SKIP_COUNTDOWN = SKIP_AMOUNT
                data["ball_presence"] = "NO" # We start skipping because no ball was detected
                data["image"] = "" #We do not need anymore the image
 
        return data

class MapPromptLLM(MapFunction):
    
    def map(self, data):

        global SKIP_AMOUNT
        global SKIP_COUNTDOWN
        global LLM
        
        prompt = """Analyze the following image from a volleyball game.  
        Check if any of the two teams is currently spiking. If yes, return the string YES. Else return the string NO. 
        For your answer, do not consider substitutes, referees or coaches. 
        If you cannot give an answer return the string NO. 
        Do not provide any text or any explanation, just the final answer in the correct format!"""

        start = time.time()

        if data["ball_presence"] in ["NO", "SKIPPED"]:
            answer = "SKIPPED"
        
        else:
            if LLM == "Test":
                choices = ("YES", "NO", "SKIP")
                answer = choices[np.random.randint(len(choices), size=1)[0]]
                time.sleep(0.25)
            else:
                answer = prompt_llm(LLM, data["image"],prompt)
        
        end = time.time()

        data["llm_time"] = end-start
        data["llm"] = LLM if data["ball_presence"] == "YES" else "NO CALL"
        data["error"] = False
        data["error_reason"] = ""

        # Check the answer of the LLM

        if answer not in ["SKIP", "SKIPPED"]:

            if answer.upper().strip() not in ["YES", "NO"]:

                data["error"] = True
                data["error_reason"] = f"LLM answer is of unknown format: {answer}"
                data["result"] = -1

            else:
                data["result"] = int(answer.upper().strip() == "YES")
        else:
            data["result"] = answer
            
        data["image"] = ""

        return data

class MapAddMetrics(MapFunction):
    def map(self, data):
        
        return {
            "Query": "spiking_notification_physical",
            "LLM": data["llm"], 

            "Error": data["error"],
            "Error Reason": data["error_reason"],

            "Result": data["result"],
            "Ball Presence": data["ball_presence"],
            "Ground Truth": int("spiking" in data["annotation"]["actions_left"] or "spiking" in data["annotation"]["actions_right"]),

            "Frame Latency" : time.time() - data["in"],
            "LLM Latency": data["llm_time"]
        }
    
###########################

from pyflink.common import Configuration
config = Configuration()
config.set_string("python.fn-execution.bundle.size", "1")
config.set_string("python.fn-execution.bundle.time", "100")
env = StreamExecutionEnvironment.get_execution_environment(config)

kafka_source = KafkaSource.builder()\
    .set_bootstrap_servers("localhost:9092")\
    .set_group_id("group_spiking_notification_physical")\
    .set_topics("volleyball_video")\
    .set_value_only_deserializer(SimpleStringSchema())\
    .set_starting_offsets(KafkaOffsetsInitializer.earliest())\
    .build()

watermark_strategy = WatermarkStrategy.for_bounded_out_of_orderness(Duration.of_seconds(0)).with_timestamp_assigner(lambda event, _ : ujson.loads(event)["timestamp"])

video_stream = env.from_source(kafka_source, watermark_strategy, "Kafka Source")

# DECODE STREAM ###
decoded_video_stream = video_stream.map(MapDecodeStream())

# APPLY CV PIPELINE
reshaped_video_stream = decoded_video_stream.map(MapResizeImage())
                                            
# APPLY OBJECT DETECTION WITH YOLO

object_detection_stream = reshaped_video_stream.map(MapYOLODetection())

# SEND FRAME TO LLM ###
llm_answer_stream = object_detection_stream.map(MapCropImage()).map(MapRecolorImage()).map(MapPromptLLM())

result_stream = llm_answer_stream.map(MapAddMetrics())

kafka_sink = KafkaSink.builder() \
                      .set_bootstrap_servers("localhost:9092") \
                      .set_record_serializer(KafkaRecordSerializationSchema.builder()
                                                                           .set_topic("spiking_notification_physical")
                                                                           .set_value_serialization_schema(SimpleStringSchema())
                                                                           .build()) \
                      .build()

result_stream.map(lambda x : ujson.dumps(x)).map(lambda x: x, Types.STRING()).sink_to(kafka_sink)

env.execute("spiking_notification_physical")

