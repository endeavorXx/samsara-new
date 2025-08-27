import time
import datetime
import ujson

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
            Based on this image, is there a license plate visible in the image? If yes, return the text of the license plate in uppercase without any whitespaces. If there is no license plate in the image, return the string SKIP.

            Do not provide any text or any explanation, just the final answer in the correct format!
        """

        start = time.time()

        if SKIP_COUNTDOWN > 0:
            answer = "SKIPPED"
            SKIP_COUNTDOWN -= 1
        
        else:
            if LLM == "Test" and LLM_VERSION == "Random":
                choices = ("SKIP", "ABC123")
                answer = choices[np.random.randint(len(choices), size=1)[0]]
                time.sleep(0.25)
            else:
                answer = prompt_llm((LLM + "-" + LLM_VERSION).lower(), data["image"],prompt)

            if answer.strip() == "" or answer.strip() == "\"\"" or answer.strip().upper() == "SKIP":
                answer = ""
                SKIP_COUNTDOWN = SKIP_AMOUNT
        
        end = time.time()

        return {
            "result" : answer.upper().strip(),
            "annotation" : data["annotation"].upper(),
            "in" : data["in"],
            "llm_time" : end-start,
            "llm" : (LLM + "-" + LLM_VERSION).lower(),
            "operator_times" : data["operator_times"]
        }

class MapGetCounts(MapFunction):
    def map(self, data):

        result_v, result_c = np.unique(data["result"], return_counts=True)
        annotation_v, annotation_c = np.unique(data["annotation"], return_counts=True)

        return {
            "result" : [(v,c) for v,c in zip(result_v, result_c)],
            "annotation" : [(v,c) for v,c in zip(annotation_v, annotation_c)],
            "in_first" : data["in_first"],
            "in_last" : data["in_last"],
            "llm_time" : data["llm_time"],
            "llm" : data["llm"],
            "operator_times" : data["operator_times"],
            "frames" : data["frames"]
        }

class MapRemoveLowCount(MapFunction):
    def map(self, data):

        return {
            "result" : [x[0] for x in data["result"] if x[1] >= 3],
            "annotation" : [x[0] for x in data["annotation"] if x[1] >= 3],
            "in_first" : data["in_first"],
            "in_last" : data["in_last"],
            "llm_time" : data["llm_time"],
            "llm" : data["llm"],
            "operator_times" : data["operator_times"],
            "frames" : data["frames"]
        }

class MapAddMetrics(MapFunction):
    def map(self, data):

        def get_accuracy(predicted_plates, ground_truth_plates):
            # Intersection Over Union
            if max(len(predicted_plates), len(ground_truth_plates)) == 0:
                return 1.0

            predicted_plates_unique = np.unique(predicted_plates)
            ground_truth_plates_unique = np.unique(ground_truth_plates)

            I = 0

            for plate in predicted_plates_unique:
                if plate in ground_truth_plates_unique:
                    I += 1

            U = (len(predicted_plates_unique)-I) + (len(ground_truth_plates_unique)-I) + I

            return I/U
        
        out = time.time()
        
        return {
            "Query": "Repeating License Plates",
            "LLM": data["llm"],
            
            "Result": np.unique(data["result"]).tolist(),
            "Ground Truth": np.unique(data["annotation"]).tolist(),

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
decoded_video_stream = video_stream.map(MapDecodeStream(lambda x : x["plate"]))

# APPLY CV PIPELINE ###
reshaped_video_stream = decoded_video_stream.map(MapRecolorImage())\
                                            .map(MapResizeImage(width=640, height=360))

# SEND FRAME TO LLM ###
llm_answer_stream = reshaped_video_stream.map(MapPromptLLM())

# APPLY FILTERS ###
filtered_stream = llm_answer_stream.filter(FilterNotEmpty())\
                                   .filter(FilterNotSkipped())

# MAP-REDUCE ###
reduced_stream = filtered_stream.map(MapChangeFormat())\
                                .window_all(TumblingEventTimeWindows.of(Time.seconds(WINDOW_SIZE)))\
                                .reduce(ReduceWindowResults())

# MODIFY WINDOW RESULT FORMAT ###
result_stream = reduced_stream.map(MapGetCounts())\
                              .map(MapRemoveLowCount())\
                              .map(MapAddMetrics())


kafka_sink = KafkaSink.builder() \
                      .set_bootstrap_servers("kafka:9093") \
                      .set_record_serializer(KafkaRecordSerializationSchema.builder()
                                                                           .set_topic("tollbooth_repeating_license_plates")
                                                                           .set_value_serialization_schema(SimpleStringSchema())
                                                                           .build()) \
                      .build()

result_stream.map(lambda x : ujson.dumps(x)).map(lambda x: x, Types.STRING()).sink_to(kafka_sink)

env.execute("Tollbooth - Repeating License Plates")
