# Multi-Modal Streaming Benchmark

## Pre-requisites (tested on Ubuntu)
- Have ollama running on your host at address 0.0.0.0:11434 (127.0.0.1 does not work)
- Install the models you want to run (e.g. Gemma3) locally (use ollama pull command)


## 1. Building the docker environment

Before starting the benchmark, you need to make sure that apache flink and kafka are running in a docker environment. After installing docker on your machine, you can use the following commands to create a docker image containing the necessary resources:


```
cd Docker
docker build -t pyflink -f pyflink.Dockerfile .
```
    
After creating the docker image, you can now compose the environment using

```
docker-compose -f env-compose.yml up -d
```

As soon as you are finished, you can stop the containers manually by executing

```
docker-compose -f env-compose.yml down
```

