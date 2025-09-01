from kafka import KafkaConsumer
import cv2 as cv
import numpy as np

import ujson

import time
import base64

from datetime import datetime


# Define Kafka consumer
"""consumer = KafkaConsumer(
    "cars_query_car_brand_recognition_optimised_skipping",
    "cars_query_car_color_recognition_optimised_skipping",
    "cars_query_license_plate_recognition_optimised_skipping",
    "cars_query_license_plate_recognition_optimised",
    "cars_query_license_plate_recognition_naive_skipping",
    "cars_query_license_plate_recognition_naive",
    "cars_grey_renault_plates_optimised_skipping",
    "cars_query_most_popular_brand_optimised_skipping",
    "cars_query_most_popular_color_brand_combination_optimised_skipping",
    "cars_query_most_popular_color_optimised_skipping",
    "cars_query_repeating_license_plates_optimised_skipping",
    "cars_query_unique_license_plates_optimised_skipping",
    "cars_query_unusual_colors_optimised_skipping",
    "stolen_car_naive",
    "license_plate_recognition_semantic",
    "license_plate_recognition_logical",
    "license_plate_recognition_physical",
    bootstrap_servers="localhost:9092",  # Kafka broker address
    auto_offset_reset="earliest",  # Start reading from the beginning
    group_id="cars",  # Consumer group ID
    enable_auto_commit=True  # Auto commit offsets 
)
"""
consumer = KafkaConsumer(
    "running_example_naive",
    "running_example_semantic",
    "running_example_logical",
    "running_example_physical",
    bootstrap_servers="localhost:9092",  # Kafka broker address
    auto_offset_reset="earliest",  # Start reading from the beginning
    group_id="cars",  # Consumer group ID
    enable_auto_commit=True  # Auto commit offsets 
)

print("Listening for messages...")


file_name = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")

out = open(f"{file_name}.txt", "w")

# Consume messages
for message in consumer:
    #print(message.topic, message.value.decode('utf-8'))

    received = time.time()

    print(f"{datetime.now().strftime('%Y_%m_%d_%H_%M_%S')} - Received: {message.topic}")

    msg = ujson.loads(message.value.decode('utf-8'))

    msg["Received"] = datetime.fromtimestamp(received).strftime('%H:%M:%S')

    if "Sent" in msg:
        msg["System Latency"] = received - msg["Sent"]
        msg["Sent"] = datetime.fromtimestamp(msg["Sent"]).strftime('%H:%M:%S')
    
    else:
        msg["System Latency First"] = received - msg["Sent First"]
        msg["System Latency Last"] = received - msg["Sent Last"]

        msg["Sent First"] = datetime.fromtimestamp(msg["Sent First"]).strftime('%H:%M:%S')
        msg["Sent Last"] = datetime.fromtimestamp(msg["Sent Last"]).strftime('%H:%M:%S')

    #out.write(message.topic)
    out.write(ujson.dumps(msg) + "\n")
    out.flush()
