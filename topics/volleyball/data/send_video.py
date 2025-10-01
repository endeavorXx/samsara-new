
import cv2 as cv
import base64
import time
import ujson
import pandas as pd
import argparse

from kafka import KafkaProducer


parser=argparse.ArgumentParser()
parser.add_argument("--topic")
parser.add_argument("--fps")
args=parser.parse_args()

topic = args.topic
fps = int(args.fps)


producer = KafkaProducer(bootstrap_servers=['localhost:9092'])

video_path = "topics/volleyball/data/0/0"

def send_message(key, value):
    producer.send(
        topic=topic, 
        key=str(key).encode(), 
        value=value
    )

annotations_df = pd.read_csv(f"{video_path}_annotations.csv")

cap = cv.VideoCapture(f"{video_path}.mp4")

frame_id = 0

while cap.isOpened() and frame_id < 100:
    ret, frame = cap.read()

    if not ret:
        print("Can't receive frame (stream end?). Exiting ...")
        break

    _, buffer = cv.imencode('.jpg', frame)
    image_encoded = base64.b64encode(buffer)

    annotation = annotations_df.iloc[frame_id]

    send_message(
        frame_id,
        ujson.dumps({    
            "frame_id": frame_id,
            "frame" : image_encoded.decode(),
            "actions" : [
                [a.strip().strip("\'") for a in annotation["actions_left"].replace("[", "").replace("]", "").split(",")], 
                [a.strip().strip("\'") for a in annotation["actions_right"].replace("[", "").replace("]", "").split(",")]
                ],
            "sent" : time.time(),
            "timestamp" : time.time_ns() // 1_000_000
        }).encode()
    )
    
    frame_id += 1

    #print(f"Sent frames: {frame_id}", end="\r")

    time.sleep(1/fps)

cap.release()

print(f"Sent {frame_id} frame(s) to topic {topic}.")
