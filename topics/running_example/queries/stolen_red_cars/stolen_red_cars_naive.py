import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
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

class MapLLMExtraction(MapFunction):
   
    def __init__(self, prompt):
        self.prompt = prompt

    def map(self, data):

        global LLM
        start = time.time()

        if LLM == "Test":
            choices = ("RED ABC", "BLACK QRF6J24")
            answer = choices[np.random.randint(len(choices), size=1)[0]]
            llm = "test"
            time.sleep(0.25)        

        else:
            llm = LLM
            answer = prompt_llm(llm, data["image"],self.prompt)

        end = time.time()
      
        """
            Possible answers of the LLM:
                - Both the car color and the plate were visible: answer should contain a string with car color and license plate
                  separated by a whitespace;
                - When color is not visible: instead of the color, return the string "color"
                - When plate is totally not visible (we accept partial plates): return the string "plate"
                - When no car is visible: return the string "empty"
        """

        data["answer"] = answer
        data["llm_time"] = end-start
        data["llm"] = llm
        data["error"] = False #Check if answer was invalid
        data["error_reason"] = "" #Why answer was invalid
        data["car_presence"] = "" #Is there a car in the image?
        data["car_color"] = "" #Color of the car
        data["car_plate"] = "" #Plate of the car

        split_answer = answer.upper().split()
        if len(split_answer) == 1:
            #Only acceptable case is when the string is "empty"
            if split_answer[0] == "EMPTY":
                data["car_presence"] = "NO"
            else: #Answer is not valid
                data["error"] = True 
                data["error_reason"] = "LLM answered with a single word != from \"EMPTY\""


        elif len(split_answer) == 2:
            #color should be the first element, plate the second. We will check at the end if the answers make sense
            data["car_presence"] = "YES"
            data["car_color"] = split_answer[0]
            data["car_plate"] = split_answer[1]

        else: #any other case is an error
            data["error"] = True
            data["error_reason"] = "LLM answer is longer than 2 words"
            
        data["image"] = "" #remove the image as it is not needed
        return data


"""
In theory, this function should be a filter that discards data if the car color is 
not black and if the plate does not start with a given signature. However, since we need
to compute performance and accuracy, we propagate all data to the sink and compute performances accordingly. 
"""
class ColorAndPlateFilter(FilterFunction):

    def __init__(self, color, partial_plate):
        self.color = color
        self.partial_plate = partial_plate

    def filter(self, data):
        return True #FilterFunction works with predicates. Return True for values that should be retained 

        """
            Shape of relevant data (contains other fields for metadata):
                data["error"] 
                data["error_reason"] 
                data["car_presence"] 
                data["car_color"] 
                data["car_plate"] 

            Possible variable states are:
                data["error"] = True/False 
                data["error_reason"] = empty string if error False, otherwise contains error reason
                data["car_presence"] = YES/NO 
                data["car_color"] = real color or string "color" if a color could not be detected
                data["car_plate"] = real license plate (even partial) or string "plate" if plate was not present

        """

class MapAddMetrics(MapFunction):
    def map(self, data):

        result = {}

        result["Query"] = "stolen_red_cars_naive"
        result["LLM"] = data["llm"] 

        result["Error"] = data["error"]
        result["Error_reason"] = data["error_reason"]

        result["Answer"] = data["answer"]
        result["Result"] = {"plate": data["car_plate"], "brand":"", "color": data["car_color"]}        
        result["Car Presence"] = data["car_presence"]
        result["Ground Truth"] = data["annotation"]

        result["Sent"] = data["sent"]

        result["Frame Latency"] = time.time() - data["in"]
        result["LLM Latency"] = data["llm_time"]


        return result 
    
                
 
###########################

env = StreamExecutionEnvironment.get_execution_environment()

#env.add_jars("file:///opt/flink/lib/flink-connector-kafka-3.4.0-1.20.jar", "file:///opt/flink/lib/kafka-clients-3.4.0.jar")


prompt_extraction = """
Analyze the image and follow these rules: If no car is visible, return the string "empty" and stop. If a car is visible, determine its color and license plate. For color: if clearly identifiable, return a string containing the exact color name in lowercase (e.g., "red", "black"); if not identifiable, return the string "color". For license plate: if any part of it is readable, return it as a string; if not readable, return the string "plate". Output exactly a single final string with both results from the color analysis and license plate analysis, with a single space between them and no punctuation. Do not add any extra text or explanation. Examples of valid outputs (do not copy, take as an example): red, ABC1234; color, plate; black, SMG.
"""
car_color = "RED"
car_plate_pattern= "ABC"
kafka_source = KafkaSource.builder()\
    .set_bootstrap_servers("localhost:9092")\
    .set_group_id("group_stolen_red_cars_naive")\
    .set_topics("tollbooth_video")\
    .set_starting_offsets(KafkaOffsetsInitializer.earliest())\
    .set_value_only_deserializer(SimpleStringSchema())\
    .build()

watermark_strategy = WatermarkStrategy.for_monotonous_timestamps().with_timestamp_assigner(lambda event, _ : ujson.loads(event)["timestamp"])

video_stream = env.from_source(kafka_source, watermark_strategy, "Kafka Source")

# DECODE STREAM ###
decoded_video_stream = video_stream.map(MapDecodeStream())

# SEND FRAME TO LLM ###
llm_answer_extract= decoded_video_stream.map(MapLLMExtraction(prompt_extraction))

filtered_stream = llm_answer_extract.filter(ColorAndPlateFilter(car_color,car_plate_pattern))

result_stream = filtered_stream.map(MapAddMetrics())

kafka_sink = KafkaSink.builder() \
                      .set_bootstrap_servers("localhost:9092") \
                      .set_record_serializer(KafkaRecordSerializationSchema.builder()
                                                                           .set_topic("stolen_red_cars_naive")
                                                                           .set_value_serialization_schema(SimpleStringSchema())
                                                                           .build()) \
                      .build()

result_stream.map(lambda x : ujson.dumps(x)).map(lambda x: x, Types.STRING()).sink_to(kafka_sink)

env.execute("stolen_red_cars_naive")
