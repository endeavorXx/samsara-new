from kafka import KafkaProducer
from kafka.admin import KafkaAdminClient, NewTopic
from time import sleep
from ratelimit import limits, sleep_and_retry

import time
import subprocess

# Reset the Kafka topic to ensure that no messages have persisted from previous calls

topics = [
    "cars_video"
]

bootstrap_server = "localhost:9092"

admin_client = KafkaAdminClient(bootstrap_servers=['localhost:9092'])

admin_client.delete_topics(topics = [t for t in topics if t in admin_client.list_topics()])



for topic in topics:
    admin_client.create_topics(new_topics = [NewTopic(topic, 1, 1)])
    print(f"Reset topic {topic}.")
