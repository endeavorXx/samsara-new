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
                "plate": decoded_data["plate"].upper(),
                "brand": decoded_data["brand"].upper(),
                "color": decoded_data["color"].upper()
            },
            "sent" : decoded_data["sent"],
            "in" : time.time()
        }

""" Logical Optimization: We move color filter before the extraction. 
    The implementation will not help performance-wise right now, as we just add the color filter in the same LLM call of the extraction.
    We expect performances to be the same. However, modifying the logical plan allows us to choose a more suitable operator during the 
    operator selection phase of the physical optimization.
"""
class MapLLMExtraction(MapFunction): 
    def __init__(self, prompt):
        self.prompt = prompt

    def map(self, data):

        global LLM
        global SKIP_AMOUNT
        global SKIP_COUNTDOWN

        answer = ""
        llm = ""

        start = time.time()

        if SKIP_COUNTDOWN > 0:
            answer = "SKIPPED"
            llm = "NO CALL"
            SKIP_COUNTDOWN -= 1
 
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
      
        """
            Possible answers of the LLM:
                - Both the car color and the plate were visible: answer should contain a string with car color and license plate
                  separated by a whitespace;
                - When color is not visible: instead of the color, return the string "color"
                - When plate is not totally not visible (we accept partial plates): return the string "plate"
                - When no car is visible: return the string "skip"
        """

        data["llm_time"] = end-start
        data["llm"] = llm
        data["error"] = False #Check if answer was invalid
        data["error_reason"] = "" #Why answer was invalid
        data["car_presence"] = "" #Is there a car in the image?
        data["car_color"] = "" #Color of the car
        data["car_plate"] = "" #Plate of the car

        split_answer = answer.upper().split()
        if len(split_answer) == 1:
            #Three possibilities: answer is "skip", meaning we need to start skipping (set the countdown) or the answer is "skipped", meaning we are already skipping, or the answer contains the plate
            if split_answer[0] == "SKIP":
                data["car_presence"] = "SKIPPED"
                SKIP_COUNTDOWN = SKIP_AMOUNT

            elif split_answer[0] == "SKIPPED": #We are already skipping
                data["car_presence"] = "NO"
            
            else: #Answer is the plate (hopefully..)
                data["car_presence"] = "YES"
                data["car_plate"] = split_answer[0]

        else: #Answer is not valid
            data["error"] = True 
            data["error_reason"] = "LLM answered with too many words"

           
        data["image"] = "" #remove the image as it is not needed

        return data

    
class MapResizeImage(MapFunction):
    def map(self, data):

        data["image"] = cv.resize(data["image"], (366, 318), interpolation=cv.INTER_AREA) #640x640 for YOLO default settings in the future
        return data

class MapCropImage(MapFunction):

    def __init__(self, x_start, x_end, y_start, y_end):
        #Box coordinates used for cropping (region specified by them) 
        self.x_start = x_start
        self.y_start = y_start
        self.x_end = x_end
        self.y_end = y_end

    def map(self, data):

        data["image"] = data["image"][self.y_start:self.y_end, self.x_start:self.x_end] 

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

        result["Query"] = "repeating_license_plates_logical"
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

env = StreamExecutionEnvironment.get_execution_environment()

#env.add_jars("file:///opt/flink/lib/flink-connector-kafka-3.4.0-1.20.jar", "file:///opt/flink/lib/kafka-clients-3.4.0.jar")

prompt_extraction = """
Analyze the image and follow these rules: If no car is visible, return the string "skip" and stop. If a car is visible, determine its license plate: if any part of it is readable, return it as a string; if not readable, return the string "plate". Output exactly a single final string containing the license plate. Do not add any punctuation. Do not add any extra text or explanation. Examples of valid outputs (do not copy, take as an example): ABC1234; plate; SMG.
"""

kafka_source = KafkaSource.builder()\
    .set_bootstrap_servers("localhost:9092")\
    .set_group_id("group_repeating_license_plates_logical")\
    .set_topics("tollbooth_video")\
    .set_starting_offsets(KafkaOffsetsInitializer.earliest())\
    .set_value_only_deserializer(SimpleStringSchema())\
    .build()

watermark_strategy = WatermarkStrategy.for_monotonous_timestamps().with_timestamp_assigner(lambda event, _ : ujson.loads(event)["timestamp"])

video_stream = env.from_source(kafka_source, watermark_strategy, "Kafka Source")

# DECODE STREAM ###
decoded_video_stream = video_stream.map(MapDecodeStream())

# CV PREPROCESSING #
cropped = decoded_video_stream.map(MapCropImage(310, 920, 120, 650)) #semantic cropping: we know the cars will always pass in a given square: crop around that part

downsampled = cropped.map(MapResizeImage())
# SEND FRAME TO LLM ###

llm_answer_extract = downsampled.map(MapLLMExtraction(prompt_extraction))

result_stream = llm_answer_extract.map(MapAddMetrics())\
                                .window_all(TumblingEventTimeWindows.of(Time.seconds(WINDOW_SIZE)))\
                                .reduce(ReduceWindowResults())\
                                .map(MapCountPlates())

kafka_sink = KafkaSink.builder() \
                      .set_bootstrap_servers("localhost:9092") \
                      .set_record_serializer(KafkaRecordSerializationSchema.builder()
                                                                           .set_topic("repeating_license_plates_logical")
                                                                           .set_value_serialization_schema(SimpleStringSchema())
                                                                           .build()) \
                      .build()

result_stream.map(lambda x : ujson.dumps(x)).map(lambda x: x, Types.STRING()).sink_to(kafka_sink)

env.execute("repeating_license_plates_logical")
