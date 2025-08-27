"""
Takes as input the txt file with the answer of the query for each frame, and 
writes a CSV file containing five columns: 
License Plate | Brand | Color | Frame Latency | LLM Latency

Each row is associated to one row of the txt file (i.e., the answer of the query for each frame).
The columns can then be cleaned/analyzed for each query scenario to extract metrics
"""



import json
import sys
import csv


def getQueryResults(input_file, output_file):
    with open(input_file, "r") as f_in, open(output_file, "w", newline="", encoding="utf-8") as f_out:
        writer = csv.writer(f_out)

        writer.writerow(["plate", "brand", "color", "frame_latency", "llm_latency"])

        for line in f_in:

            line = line.strip()
            if not line:
                continue

            try:
                data = json.loads(line)
                result = data.get("Result", {})
                plate = result.get("plate", "")
                brand = result.get("brand", "")
                color = result.get("color", "")
                frame_latency = data.get("Frame Latency", None)
                llm_latency = data.get("LLM Latency", None)


                writer.writerow([plate, brand, color, frame_latency, llm_latency])
            except json.JSONDecodeError as e:
                print("Error parsing json")


getQueryResults(sys.argv[1], sys.argv[2])
