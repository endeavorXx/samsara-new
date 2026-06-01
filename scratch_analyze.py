import json
import sys

def analyze_file(file_path):
    total_frames, skipped_frames, llm_called_frames = 0, 0, 0
    total_frame_latency, total_llm_latency = 0, 0
    tp, fp, tn, fn = 0, 0, 0, 0
    last_valid_result = 0

    with open(file_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            data = json.loads(line)
            total_frames += 1
            
            gt = int(data["Ground Truth"])
            res = data["Result"]
            
            total_frame_latency += data["Frame Latency"]
            total_llm_latency += data["LLM Latency"]
            
            if res == "SKIPPED":
                skipped_frames += 1
                pred = last_valid_result
            elif res == "SKIP":
                llm_called_frames += 1
                pred = 0
                last_valid_result = 0
            else:
                llm_called_frames += 1
                if isinstance(res, (int, float)):
                    pred = int(res)
                else:
                    pred = 1 if ("1" in str(res) or "yes" in str(res).lower()) else 0
                last_valid_result = pred
                
            if pred == 1 and gt == 1: tp += 1
            elif pred == 1 and gt == 0: fp += 1
            elif pred == 0 and gt == 0: tn += 1
            elif pred == 0 and gt == 1: fn += 1

    throughput = total_frames / total_llm_latency if total_llm_latency > 0 else 0
    accuracy = (tp + tn) / total_frames if total_frames > 0 else 0
    avg_llm_latency = total_llm_latency / llm_called_frames if llm_called_frames > 0 else 0
    avg_frame_latency = total_frame_latency / total_frames if total_frames > 0 else 0
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0

    return {
        "frames": total_frames,
        "llm_calls": llm_called_frames,
        "skipped": skipped_frames,
        "avg_frame_latency": avg_frame_latency,
        "avg_llm_latency": avg_llm_latency,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "throughput": throughput,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn
    }

qwen_file = "/home/ubuntu/vashu/Samsara/results/Qwen2.5-VL-3B-Instruct-quantized.w8a8/2025_10_02_15_59_48/volleyball/10-10/spiking_notification_semantic.txt"
azure_file = "/home/ubuntu/vashu/Samsara/results/azure/2026_05_25_09_10_13/volleyball/10-10/spiking_notification_semantic.txt"

print("Analyzing Qwen2.5...")
qwen_res = analyze_file(qwen_file)
print("Analyzing Azure...")
azure_res = analyze_file(azure_file)

print("\n--- QWEN 2.5 (3B Quantized) ---")
print(f"Accuracy: {qwen_res['accuracy']:.2%} | Precision: {qwen_res['precision']:.2%} | Recall: {qwen_res['recall']:.2%}")
print(f"TP: {qwen_res['tp']}, FP: {qwen_res['fp']}, TN: {qwen_res['tn']}, FN: {qwen_res['fn']}")
print(f"Average LLM Latency: {qwen_res['avg_llm_latency']:.4f}s")
print(f"Throughput: {qwen_res['throughput']:.2f} FPS")

print("\n--- AZURE OPENAI ---")
print(f"Accuracy: {azure_res['accuracy']:.2%} | Precision: {azure_res['precision']:.2%} | Recall: {azure_res['recall']:.2%}")
print(f"TP: {azure_res['tp']}, FP: {azure_res['fp']}, TN: {azure_res['tn']}, FN: {azure_res['fn']}")
print(f"Average LLM Latency: {azure_res['avg_llm_latency']:.4f}s")
print(f"Throughput: {azure_res['throughput']:.2f} FPS")
