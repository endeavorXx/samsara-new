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
from ultralytics import YOLO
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
from helper_functions import *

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
                "plate": decoded_data["plate"].upper(),
                "brand": decoded_data["brand"].upper(),
                "color": decoded_data["color"].upper()
            },
            "sent" : decoded_data["sent"],
            "in" : time.time()
        }

"""
At the end of this function, data["car_presence"] can contain:
- "YES" if a car was detected
- "NO" if a car was not detected
- "SKIPPED" if we are in the middle of a skipping phase, and the image was not checked
"""
class MapYOLODetection(MapFunction):
    def map(self, data): 

        global YOLO_MODEL #should avoid reloading the model every time
        global SKIP_AMOUNT
        global SKIP_COUNTDOWN
        
        VEHICLE_CLASSES = ["car", "truck", "bus"] 
        data["car_presence"] = "" #Is there a car in the image?
        

        if SKIP_COUNTDOWN > 0:
            SKIP_COUNTDOWN -= 1
            data["car_presence"] = "SKIPPED" #We are skipping, but a car might be there
            data["image"] = "" #We do not need anymore the image

        else: 
            results = YOLO_MODEL(data["image"], verbose=False)            
            result = results[0] # One image processed -> max 1 answer from YOLO

            car_box = False

            for box in result.boxes:
                class_id = int(box.cls[0])
                label = result.names[class_id]

                if label.lower() in VEHICLE_CLASSES:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    car_box = True
                    data["car_presence"] = "YES"
                    data["image"] = data["image"][y1:y2, x1:x2] #crop image based on YOLO boxes
                    #cv.imwrite(f"{data['frame_id']}.jpg", data['image']) # FOR DEBUG PURPOSES
                    #stop after finding a car, max 1 per image
                    break 
            
            if car_box == False: #we did not detect a car            
                SKIP_COUNTDOWN = SKIP_AMOUNT
                data["car_presence"] = "NO" # We start skipping because no car was detected
                data["image"] = "" #We do not need anymore the image
 
        return data

class MapLLMExtraction(MapFunction): 
    def __init__(self, prompt):
        self.prompt = prompt

    def map(self, data):

        global SKIP_AMOUNT
        global SKIP_COUNTDOWN
        global LLM
    
        answer = ""
        llm = ""

        start = time.time()

        if data["car_presence"] != "YES":
            llm = "NO CALL"

        else:
            if LLM == "Test":
                choices = ("AUDI RED", "AUDI BLACK", "color")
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
        data["car_brand"] = ""
        data["car_plate"] = ""
        data["car_color"] = ""


        answer = answer.upper().split()
        if len(answer) != 2:
            data["error"] = True 
            data["error_reason"] = "LLM answered number of words different than 2. Answer was: "+''.join(answer)

        else:
            data["car_brand"] = answer[0]
            data["car_color"] = answer[1]
            data["image"] = "" #remove the image as it is not needed

        return data

    
class MapResizeImage(MapFunction):

    def __init__(self, size_x, size_y):
        self.size_x = size_x
        self.size_y = size_y

    def map(self, data):

        if data["image"] == "":
            return data

        data["image"] = cv.resize(data["image"], (self.size_x, self.size_y), interpolation=cv.INTER_AREA) #640x640 for YOLO default settings 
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

        result["Query"] = "most_popular_brand_color_physical"
        result["LLM"] = [data["llm"]] 

        result["Error"] = [data["error"]]
        result["Error_reason"] = [data["error_reason"]]

        result["Result"] = [{"plate": data["car_plate"], "brand":data["car_brand"], "color": data["car_color"]}]
        result["Car Presence"] = [data["car_presence"]]
        result["Ground Truth"] = [data["annotation"]]

        result["Sent"] = [data["sent"]]
        result["Ingested"] = [data["in"]]
        result["Frame Latency"] = [time.time() - data["in"]]
        result["LLM Latency"] = [data["llm_time"]]
        result["Frame ID"] = [data["frame_id"]]


        return result 

class MapPopularCombination(MapFunction):
    def map(self, data): 

        res = {}
        for dic in data["Result"]: 
            if dic["color"] == "COLOR" or dic["brand"] == "BRAND" : 
                continue

            if dic["color"] == "GREY": #uniform gray and grey, the LLM might mess up
                dic["color"] = "GRAY"

            composed_key = (dic["color"], dic["brand"])

            if composed_key[0] == "" or composed_key[1] == "":
                continue

            if composed_key in res:
                res[composed_key] +=1
            else:
                res[composed_key] = 1

        if len(res) == 0:
            data["Result"] = ("", "")
        else:
            data["Result"] = max(res, key=res.get, default=None) 

        return data
  
    
     
###########################

env = StreamExecutionEnvironment.get_execution_environment()

prompt_extraction = """
Analyze the image and follow these rules: Extract the car brand and car color from the image. For the brand: if clearly identifiable, return a string containing the exact brand name in lowercase (e.g. "renault"); if not identifiable, return the string "brand". For the color: if clearly identifiable, return a string containing the exact color name in lowercase (e.g., "red", "black"); if not identifiable, return the string "color". Output exactly a single final string with the result from the brand and color analysis in this exact order (brand, color). Do not add any punctuation. Do not add any extra text or explanation. Examples of valid outputs (do not copy, take as an example): renault red; audi color; brand black.


"""

kafka_source = KafkaSource.builder()\
    .set_bootstrap_servers("localhost:9092")\
    .set_group_id("group_most_popular_brand_color_physical")\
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

downsampled = cropped.map(MapResizeImage(640, 640))

object_detection = downsampled.map(MapYOLODetection())

llm_reduction = object_detection.map(MapResizeImage(366, 318))

llm_answer_extract = llm_reduction.map(MapLLMExtraction(prompt_extraction))


result_stream = llm_answer_extract.map(MapAddMetrics())\
                                .window_all(TumblingEventTimeWindows.of(Time.seconds(WINDOW_SIZE)))\
                                .reduce(ReduceWindowResults())\
                                .map(MapPopularCombination())



kafka_sink = KafkaSink.builder() \
                      .set_bootstrap_servers("localhost:9092") \
                      .set_record_serializer(KafkaRecordSerializationSchema.builder()
                                                                           .set_topic("most_popular_brand_color_physical")
                                                                           .set_value_serialization_schema(SimpleStringSchema())
                                                                           .build()) \
                      .build()

result_stream.map(lambda x : ujson.dumps(x)).map(lambda x: x, Types.STRING()).sink_to(kafka_sink)

env.execute("most_popular_brand_color_physical")
