import time
import datetime
import ujson
from collections import Counter

import numpy as np

from pyflink.common import Types, Time, WatermarkStrategy, Duration
from pyflink.common.serialization import SimpleStringSchema

from pyflink.datastream import StreamExecutionEnvironment
from pyflink.datastream.connectors.kafka import KafkaSink, KafkaRecordSerializationSchema, KafkaSource
from pyflink.datastream.functions import MapFunction
from pyflink.datastream.window import TumblingEventTimeWindows

from llm_call import prompt_llm
from helper_functions import *

with open('/tmp/config.json') as f:
    config = ujson.load(f)

FPS = config["System"]["input_fps"]
WINDOW_SIZE = config["System"]["window_size"]
SKIP_AMOUNT = config["System"]["skip_amount"]
SKIP_COUNTDOWN = -1

LLM = config["LLM"]["model_name"]
LLM_VERSION = config["LLM"]["model_version"]

### MAP FUNCTIONS #########

class MapPromptLLM(MapFunction):

    def map(self, data):

        global SKIP_AMOUNT
        global SKIP_COUNTDOWN
        global LLM

        prompt = """
            Is there a car visible in this image? If yes, return the color of the car (do not take into consideration the bumper). The answer should be in lowercase and use only primary colors (e.g. black, white, gray, red, blue, etc.), also consider silver to be gray. In case that there are two cars in the frame, return the color of the one which has a visible license plate. If there is no car in the image return the string SKIP.

            Do not provide any text or any explanation, just the final answer in the correct format! 
        """

        start = time.time()

        if SKIP_COUNTDOWN > 0:
            answer = "SKIPPED"
            SKIP_COUNTDOWN -= 1
        
        else:
            if LLM == "Test" and LLM_VERSION == "Random":
                choices = ("SKIP", "grey", "red", "white")
                answer = choices[np.random.randint(len(choices), size=1)[0]]
                time.sleep(0.25)
            else:
                answer = prompt_llm((LLM + "-" + LLM_VERSION).lower(), data["image"],prompt)

            if answer.strip() == "" or answer.strip() == "\"\"" or answer.strip().upper() == "SKIP":
                answer = ""
                SKIP_COUNTDOWN = SKIP_AMOUNT

        answer = answer.lower().strip().replace("gray", "grey")
        annotation = data["annotation"].lower().strip().replace("gray", "grey")
        
        end = time.time()

        return {
            "result" : answer,
            "annotation" : annotation,
            "in" : data["in"],
            "llm_time" : end-start,
            "llm" : (LLM + "-" + LLM_VERSION).lower(),
            "operator_times" : data["operator_times"]
        }

class MapAddMetrics(MapFunction):
    def map(self, data):
        def get_accuracy(predicted_colors, ground_truth_colors):
            
            most_common_prediction = Counter(predicted_colors).most_common(1)[0][0]
            most_common_annotation = Counter(ground_truth_colors).most_common(1)[0][0]

            if most_common_prediction != most_common_annotation:
                return 0.0
            
            TP = 0
            TN = 0

            for predicted_color, ground_truth_color in zip(predicted_colors, ground_truth_colors):
                if ground_truth_color == most_common_annotation and predicted_color == ground_truth_color:
                    TP += 1
                
                if ground_truth_color != most_common_annotation and predicted_color != ground_truth_color:
                    TN += 1

            return (TP + TN) / len(predicted_colors)
        
        out = time.time()
        
        return {
            "Query": "Most Popular Color",
            "LLM": data["llm"],
            
            "Result": Counter(data["result"]).most_common(1)[0],
            "Ground Truth": Counter(data["annotation"]).most_common(1)[0],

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
    .set_group_id("tollbooth")\
    .set_topics("tollbooth_video")\
    .set_value_only_deserializer(SimpleStringSchema())\
    .build()

watermark_strategy = WatermarkStrategy.for_bounded_out_of_orderness(Duration.of_seconds(0)).with_timestamp_assigner(lambda event, _ : ujson.loads(event)["timestamp"])

video_stream = env.from_source(kafka_source, watermark_strategy, "Kafka Source")

# DECODE STREAM ###
decoded_video_stream = video_stream.map(MapDecodeStream(lambda x : x["color"]))

# APPLY CV PIPELINE
reshaped_video_stream = decoded_video_stream.map(MapResizeImage(width=640, height=360))

# SEND FRAME TO LLM ###
llm_answer_stream = reshaped_video_stream.map(MapPromptLLM())

# APPLY FILTERS ###
filtered_stream = llm_answer_stream.filter(FilterNotEmpty()) \
                                   .filter(FilterNotSkipped())

# MAP-REDUCE ###
reduced_stream = filtered_stream.map(MapChangeFormat())\
                                .window_all(TumblingEventTimeWindows.of(Time.seconds(WINDOW_SIZE)))\
                                .reduce(ReduceWindowResults())

result_stream = reduced_stream.map(MapAddMetrics())

kafka_sink = KafkaSink.builder() \
                      .set_bootstrap_servers("kafka:9093") \
                      .set_record_serializer(KafkaRecordSerializationSchema.builder()
                                                                           .set_topic("tollbooth_most_popular_color")
                                                                           .set_value_serialization_schema(SimpleStringSchema())
                                                                           .build()) \
                      .build()

result_stream.map(lambda x : ujson.dumps(x)).map(lambda x: x, Types.STRING()).sink_to(kafka_sink)

env.execute("Tollbooth - Most Popular Color")
