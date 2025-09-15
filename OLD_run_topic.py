import subprocess
import os
import time
import ujson
import logging
import subprocess

from kafka import KafkaConsumer
from pathlib import Path
from datetime import datetime

def run_command(command : str):
    try:
        result = subprocess.run(
            command.split(" "),
            capture_output=True,
            text=True,
            check=True
        )
        
        logging.info(f"Command succeeded: {' '.join(result.args)}")
        if result.stdout != "":
            for line in result.stdout.split("\n"):
                logging.info(f"STDOUT: {line}")
        if result.stderr != "":
            logging.info(f"STDERR: {result.stderr}")

    except subprocess.CalledProcessError as e:
        logging.error(f"Command failed: {e.cmd}")
        if e.returncode != "":
            logging.error(f"Exit code: {e.returncode}")
        if e.stdout != "":
            logging.error(f"Exit code: {e.stdout}")
        if e.stderr != "":
            logging.error(f"Exit code: {e.stderr}")

# Load config file
with open('config.json') as f:
    config = ujson.load(f)

TOPIC = config["run_topic"]

# Create folder for results + logging
LLM = config["LLM"]["model_name"]
LLM_VERSION = config["LLM"]["model_version"]
WINDOW_SIZE = config["system"]["window_size"]
SKIP_AMOUNT = config["system"]["skip_amount"]

SAVE_PATH = f"results/{LLM}/{LLM_VERSION}/{TOPIC}/{WINDOW_SIZE}_{SKIP_AMOUNT}/{datetime.now().strftime('%Y_%m_%d_%H_%M_%S')}"

Path(SAVE_PATH).mkdir(parents=True, exist_ok=True)

logger = logging.getLogger(__name__)
logging.basicConfig(filename=f'{SAVE_PATH}/run.log', encoding='utf-8', level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logging.getLogger("kafka").setLevel(logging.WARNING)

# Start docker
os.system(f"docker compose -f Docker/env-compose.yml up -d")

time.sleep(10)


# Copy the relevant files to the jobmanager
run_command("docker cp llm_call.py jobmanager:/tmp/llm_call.py")
run_command("docker cp helper_functions.py jobmanager:/tmp/helper_functions.py")
run_command("docker cp config.json jobmanager:/tmp/config.json")
run_command("docker cp yolo11n.pt jobmanager:/tmp/yolo11n.pt")


# Create the kafka topic (if not existent)
KAFKA_TOPIC = config["topics"][TOPIC]["kafka_topic"]

run_command(f"docker exec -it docker-kafka-1 kafka-topics.sh --create --topic {KAFKA_TOPIC} --bootstrap-server localhost:9092 --partitions 1 --replication-factor 1 --if-not-exists")

# Send the video
FPS = config["system"]["input_fps"]
VIDEO_SENDER = config["topics"][TOPIC]["video_sender"]

run_command(f"python3 {VIDEO_SENDER} --topic {KAFKA_TOPIC} --fps {FPS}")

# Query Name (Job Name) : Query Path
QUERIES = config["topics"][TOPIC]["queries"]

logging.info("")

for query_name, query_path in QUERIES.items():

    logger.info(f'Listening on: {query_name}')

    # Create the kafka consumer
    consumer = KafkaConsumer(
        query_name, 
        bootstrap_servers="localhost:9092",  # Kafka broker address
        auto_offset_reset="earliest",  # Start reading from the beginning
        group_id=None,  # Consumer group ID
        enable_auto_commit=True  # Auto commit offsets
    )

    # Copy the query to the jobmanager
    run_command(f"docker cp {query_path} jobmanager:/tmp/query.py")
    
    # Submit the job to flink
    run_command("docker exec -d jobmanager flink run -py /tmp/query.py --pyFiles /tmp/llm_call.py /tmp/config.json")
    
    # Wait to ensure that the job was submitted (high waiting time due to warmup frame sending)
    time.sleep(30)
    # Get the Job ID
    
    JOB_ID = subprocess.check_output(f"""docker exec jobmanager flink list | awk -F' : ' -v job="{query_name}" '$3 ~ ("^" job " \\\\(") {{ print $2 }}'""", shell=True, text=True).strip()
    
    logging.info(f"Job \"{query_name}\" was submitted with Job ID {JOB_ID}")
    
 
    # Start polling messages
    idle_timeout = 20
    last_message_time = time.time()
    received_messages = 0

    out = open(f"{SAVE_PATH}/{query_name}.txt", "w")

    while True:
        msg_pack = consumer.poll(timeout_ms=1000)
        if msg_pack:
            for _, messages in msg_pack.items():
                for message in messages:
                    out.write(ujson.dumps(ujson.loads(message.value.decode('utf-8'))) + "\n")
                    out.flush()

                    received_messages += 1
                    last_message_time = time.time()
        else:
            if time.time() - last_message_time > idle_timeout:
                logging.info(f"CONSUMER TIMED OUT: Last message received {idle_timeout/60} minutes ago. Exiting.")
                logging.info(f"Received {received_messages} messages.")
                break

    time.sleep(20)

    # Terminate the job
    run_command(f"docker exec jobmanager flink cancel {JOB_ID}")
    time.sleep(5)

    logging.info("")


# End docker
os.system("docker compose -f Docker/env-compose.yml down")
