#!/usr/bin/bash 

ENV_DIR="environment"
mkdir -p "$ENV_DIR"

# Download JDK

if [ ! -d "$ENV_DIR/jdk-17.0.9" ]; then

    echo "JDK was not found. Downloading jdk-17.0.9 ..."

    wget -P "$ENV_DIR" https://download.oracle.com/java/17/archive/jdk-17.0.9_linux-x64_bin.tar.gz
    tar -xvzf "$ENV_DIR/jdk-17.0.9_linux-x64_bin.tar.gz" -C "$ENV_DIR/"
    rm "$ENV_DIR/jdk-17.0.9_linux-x64_bin.tar.gz"

else

    echo "JDK was already downloaded."

fi




# Download Apache Flink and JARs

if [ ! -d "$ENV_DIR/flink-1.20.3" ]; then

    echo "Apache Flink was not found. Downloading flink-1.20.3 ..."

    wget -P "$ENV_DIR/" https://dlcdn.apache.org/flink/flink-1.20.3/flink-1.20.3-bin-scala_2.12.tgz 

    tar -xvzf "$ENV_DIR/flink-1.20.3-bin-scala_2.12.tgz" -C "$ENV_DIR/"
    rm "$ENV_DIR/flink-1.20.3-bin-scala_2.12.tgz"

    wget -P "$ENV_DIR/flink-1.20.3/lib" https://repo.maven.apache.org/maven2/org/apache/flink/flink-connector-kafka/3.4.0-1.20/flink-connector-kafka-3.4.0-1.20.jar
    wget -P "$ENV_DIR/flink-1.20.3/lib" https://repo.maven.apache.org/maven2/org/apache/kafka/kafka-clients/3.4.0/kafka-clients-3.4.0.jar
    
else

    echo "Apache Flink was already downloaded."

fi

# Download Apache Kafka

if [ ! -d "$ENV_DIR/kafka_2.13-4.1.0" ]; then

    echo "Apache Kafka was not found. Downloading kafka-2.13-4.1.0 ..."

    wget -P "$ENV_DIR/" https://archive.apache.org/dist/kafka/4.1.0/kafka_2.13-4.1.0.tgz
    tar -xvzf "$ENV_DIR/kafka_2.13-4.1.0.tgz" -C "$ENV_DIR/"
    rm "$ENV_DIR/kafka_2.13-4.1.0.tgz"

else

    echo "Apache Kafka was already downloaded."

fi

# Create conda env
source ~/miniconda3/etc/profile.d/conda.sh
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main || true
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r || true
conda create -n samsara python=3.11.7 -y
conda activate samsara
pip install setuptools wheel
pip install -r requirements.txt
pip install ujson ultralytics ollama kafka-python kafka-connect-py ComplexJSON dash dash-bootstrap-components dash-core-components dash-html-components dash-table dash_dangerously_set_inner_html plotly scikit-plot torch torchvision
