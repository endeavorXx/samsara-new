import time
import base64
import ujson

import numpy as np
import cv2 as cv

from pyflink.datastream.functions import MapFunction, ReduceFunction, FilterFunction

### MAP FUNCTIONS ######

class MapDecodeStream(MapFunction):

    def __init__(self, get_annotation):
        super().__init__()

        self.get_annotation = get_annotation
    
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
            "annotation" : self.get_annotation(decoded_data),
            "in" : time.time(),
            "operator_times" : [end-start]
        }

class MapResizeImage(MapFunction):

    def __init__(self, width, height):
        super().__init__()

        self.width = width
        self.height = height

    def map(self, data):
        start = time.time()
        
        image = cv.resize(data["image"], (self.width, self.height), interpolation=cv.INTER_AREA)

        end = time.time()
        data["operator_times"].append(end-start)

        return {
            "image" : image,
            "annotation" : data["annotation"],
            "in" : data["in"],
            "operator_times" : [end-start]
        }
    
class MapRecolorImage(MapFunction):
    
    def map(self, data):
        start = time.time()
        
        image = cv.cvtColor(data["image"], cv.COLOR_BGR2GRAY)
        
        end = time.time()
        data["operator_times"].append(end-start)

        return {
            "image" : image,
            "annotation" : data["annotation"],
            "in" : data["in"],
            "operator_times" : [end-start]
        }

class MapChangeFormat(MapFunction):
    def map(self, data):
        return {
            "result" : [data["result"]],
            "annotation" : [data["annotation"]],
            "in_first" : data["in"],
            "in_last" : data["in"],
            "llm_time" : [data["llm_time"]],
            "llm" : data["llm"],
            "operator_times" : data["operator_times"],
            "frames" : 1
        }
    
###############

### REDUCE FUNCTIONS ######

class ReduceWindowResults(ReduceFunction):

    def reduce(self, value1, value2):
        return {
            "result" : [*value1["result"], *value2["result"]],
            "annotation" : [*value1["annotation"], *value2["annotation"]],
            "in_first" : min(value1["in_first"], value2["in_first"]),
            "in_last" : max(value1["in_last"], value2["in_last"]),
            "llm_time" : [*value1["llm_time"], *value2["llm_time"]],
            "llm" : value1["llm"],
            "operator_times" : [value1["operator_times"][i] + value2["operator_times"][i] for i in range(len(value1["operator_times"]))],
            "frames" : value1["frames"] + value2["frames"]
        }

###############

### FILTER FUNCTIONS ######

class FilterNotEmpty(FilterFunction):
    def filter(self, data):
        return data["result"] != ""

class FilterNotSkipped(FilterFunction):
    def filter(self, data):
        return data["result"].upper() not in ["SKIPPED", "SKIP"]

###############

