import json
import sys

file_path = "/home/ubuntu/vashu/Samsara/results/azure/2026_05_25_11_06_15/running_example_aider/10-10/stolen_red_cars_aider_iter2.txt"

total_frames = 0
llm_called_frames = 0
skipped_frames = 0
total_frame_latency = 0
total_llm_latency = 0

with open(file_path, "r") as f:
    for line in f:
        line = line.strip()
        if not line: continue
        data = json.loads(line)
        total_frames += 1
        
        total_frame_latency += data.get("Frame Latency", 0)
        total_llm_latency += data.get("LLM Latency", 0)
        
        if data.get("LLM", "NO CALL") != "NO CALL":
            llm_called_frames += 1
        else:
            skipped_frames += 1

throughput = total_frames / total_llm_latency if total_llm_latency > 0 else 0
avg_llm_latency = total_llm_latency / llm_called_frames if llm_called_frames > 0 else 0
avg_frame_latency = total_frame_latency / total_frames if total_frames > 0 else 0

print("--- stolen_red_cars_aider_iter2 ---")
print(f"Total Frames Processed: {total_frames}")
print(f"LLM Calls: {llm_called_frames} ({llm_called_frames/total_frames:.1%} of frames)")
print(f"Skipped Frames (CV Filter/Skipping): {skipped_frames}")
print(f"Average Frame Latency: {avg_frame_latency*1000:.2f} ms")
print(f"Average LLM Latency (when called): {avg_llm_latency:.2f} s")
print(f"Throughput: {throughput:.2f} FPS")
