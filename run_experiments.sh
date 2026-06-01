#!/usr/bin/bash 

TOPICS=("running_example_aider")
#TOPICS=("running_example" "tollbooth" "volleyball")

OUT=$(date +'%Y_%m_%d_%H_%M_%S')
mkdir -p "logs/$OUT"

echo "Output folder: logs/$OUT"

for TOPIC in ${TOPICS[@]}; do
    echo
    echo "Running topic: $TOPIC"
    bash run_query.sh $TOPIC $OUT > "logs/$OUT/$TOPIC.txt"
done
