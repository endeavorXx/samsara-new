
import cv2 as cv
import base64
import time
import ujson
import argparse

from kafka import KafkaProducer


import subprocess

parser=argparse.ArgumentParser()
parser.add_argument("--topic")
parser.add_argument("--fps")
parser.add_argument("--frame-limit", type=int, default=None)
parser.add_argument("--bootstrap-server", default="localhost:9092")
args=parser.parse_args()

topic = args.topic
fps = int(args.fps)
frame_limit = args.frame_limit
bootstrap_server = args.bootstrap_server

producer = KafkaProducer(bootstrap_servers=[bootstrap_server])

video_path = "topics/running_example/data/cars-me/04/0_RED"

def send_message(key, value):
    producer.send(
        topic=topic, 
        key=str(key).encode(), 
        value=value
    )

annotations = []

with open(f"{video_path}.csv", "r") as af:
    for line in af.readlines():
        annotations.append(line.rstrip().split(","))


cap = cv.VideoCapture(f"{video_path}.mp4")

frame_id = 0

while cap.isOpened(): 
    ret, frame = cap.read()

    if not ret:
        print("Can't receive frame (stream end?). Exiting ...")
        break
    
    if frame_limit is not None and frame_id >= frame_limit:
        print(f"Reached frame limit of {frame_limit}. Exiting ...")
        break

    _, buffer = cv.imencode('.jpg', frame)
    image_encoded = base64.b64encode(buffer)

    annotation = annotations[frame_id]

    send_message(
        frame_id,
        ujson.dumps({    
            "frame_id": frame_id,
            "frame" : image_encoded.decode(),
            "plate" : annotation[0],
            "brand" : annotation[1],
            "color" : annotation[2],
            "sent" : time.time(),
            "timestamp" : time.time_ns() // 1_000_000
        }).encode()
    )
    
    frame_id += 1

    #print(f"Sent frames: {frame_id}", end="\r")

    time.sleep(1/fps)

producer.flush()
cap.release()
print(f"Sent {frame_id} frame(s) to topic {topic}.")
