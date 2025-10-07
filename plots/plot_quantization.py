import pandas as pd
import numpy as np
import glob

import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.lines import Line2D


import stolen_red_cars_metrics

import car_brand_recognition_metrics
import car_color_recognition_metrics
import license_plate_recognition_metrics
import most_popular_brand_metrics
import most_popular_brand_color_metrics
import most_popular_color_metrics
import red_ford_plates_metrics
import repeating_license_plates_metrics
import unique_license_plates_metrics

import amount_of_jumping_players_metrics
import most_offensive_team_metrics
import spiking_notification_metrics
import top_3_actions_metrics

models = {
    "Qwen2.5-VL-3B-Instruct" : "2025_10_03_06_06_39/*/10-10",
    "Qwen2.5-VL-3B-Instruct-quantized.w8a8" : "2025_10_02_15_59_48/*/10-10",
    "Qwen2.5-VL-7B-Instruct" : "2025_10_01_19_49_33/*/10-10",
    "Qwen2.5-VL-7B-Instruct-quantized.w8a8" : "2025_10_02_06_43_33/*/10-10",
    "Qwen2.5-VL-72B-Instruct" : "2025_10_04_08_40_00/*/10-10",
    "Qwen2.5-VL-72B-Instruct-quantized.w8a8" : "2025_10_03_16_33_44/*/10-10",
}

query_metrics = {
    # Running Example
    "stolen_red_cars" : stolen_red_cars_metrics.get_metrics,
    
    # Tollbooth
    "car_brand_recognition" : car_brand_recognition_metrics.get_metrics,
    "car_color_recognition" : car_color_recognition_metrics.get_metrics,
    "license_plate_recognition" : license_plate_recognition_metrics.get_metrics,
    "most_popular_brand" : most_popular_brand_metrics.get_metrics,
    "most_popular_brand_color" : most_popular_brand_color_metrics.get_metrics,
    "most_popular_color" : most_popular_color_metrics.get_metrics,
    "red_ford_plates" : red_ford_plates_metrics.get_metrics,
    "repeating_license_plates" : repeating_license_plates_metrics.get_metrics,
    "unique_license_plates" : unique_license_plates_metrics.get_metrics,

    # Volleyball
    "amount_of_jumping_players" : amount_of_jumping_players_metrics.get_metrics,
    "most_offensive_team" : most_offensive_team_metrics.get_metrics,
    "spiking_notification" : spiking_notification_metrics.get_metrics,
    "top_3_actions" : top_3_actions_metrics.get_metrics,

}

data = {
    "Model": [],
    "Topic": [],
    "Query" : [],
    "Optimization Level": [],
    "Mean Throughput (System)" : [],
    "Mean Throughput (LLM)" : [],
    "Mean Accuracy" : [],
    "Mean F1 Score" : [],
    "Mean Precision" : [],
    "Mean Recall" : [],
    "Quantized" : []
}


for model in models.keys():
    print(model)
    for topic_path in glob.glob(f"results/{model}/{models[model]}"):
        topic = topic_path.split("/")[3]

        print(f"  {topic}")

        for query_path in sorted(glob.glob(f"{topic_path}/*")):
            query = query_path.split("/")[-1].replace(".txt", "")

            #if not query.startswith("top_3_actions"):
            #    continue

            #print(f"    {query}")

            df_query = pd.read_json(query_path, lines=True)

            if len(df_query) == 0:
                print(f"    {query}")
                continue

            TP, TN, FP, FN, ACC, P, R, F1 = query_metrics["_".join(query.split("_")[:-1])](df_query)
            #print(f"      {TP, TN, FP, FN, ACC, P, R, F1}")
            #print(f"      Accuracy: {ACC}")
            #print(f"      F1: {F1}")

            frame_latency = df_query["Frame Latency"]

            if topic == "tollbooth":
                if df_query["Frame Latency"].dtype != "float64":
                    frame_latency = df_query["Frame Latency"].apply(lambda x: np.mean(x))

            if topic == "volleyball" and not query.startswith("spiking_notification"):

                df_query["Window Frames"] = df_query["Processed Frames"] + df_query["Error Frames"]

                if "Skipped Frames" in df_query.columns:
                    df_query["Window Frames"] = df_query["Window Frames"] + df_query["Skipped Frames"]

                frame_latency = df_query["Frame Latency"] / df_query["Window Frames"]

            llm_latency = df_query["LLM Latency"]

            if topic == "tollbooth":
                if df_query["LLM Latency"].dtype != "float64":
                    llm_latency = df_query["LLM Latency"].apply(lambda x: np.mean(x))

            #print(f"      Latency: {latency.mean()}")

            data["Model"].append(model)
            data["Optimization Level"].append(query.split("_")[-1])
            data["Topic"].append(topic)
            data["Query"].append("_".join(query.split("_")[:-1]))
            data["Mean Throughput (System)"].append(1 / frame_latency.mean())
            data["Mean Throughput (LLM)"].append(1 / llm_latency.mean())
            data["Mean Accuracy"].append(ACC)
            data["Mean F1 Score"].append(F1)
            data["Mean Precision"].append(P)
            data["Mean Recall"].append(R)
            data["Quantized"].append("quantized" in model)

            if topic == "volleyball" and query.split("_")[-1] == "logical":
                data["Model"].append(model)
                data["Optimization Level"].append("physical")
                data["Topic"].append(topic)
                data["Query"].append("_".join(query.split("_")[:-1]))
                data["Mean Throughput (System)"].append(1 / frame_latency.mean())
                data["Mean Throughput (LLM)"].append(1 / llm_latency.mean())
                data["Mean Accuracy"].append(ACC)
                data["Mean F1 Score"].append(F1) 
                data["Mean Precision"].append(P)
                data["Mean Recall"].append(R)
                data["Quantized"].append("quantized" in model)

        print("")
    
    print("")

data_df = pd.DataFrame(data)

data_df.to_csv("plots/results.csv")

def rename_opt_level(l):
    match l:
        case "naive":
            return "Naive"
        case "semantic":
            return "Semantic"
        case "logical":
            return "Semantic + Logical"
        case "physical":
            return "Semantic + Logical + Physical"
        case _:
            return l

data_df["Optimization Level"] = data_df["Optimization Level"].apply(lambda x : rename_opt_level(x))

symbols = ["x", "o", "v", "s", "p", "*", "h", "^"]
cmap = cm.get_cmap('tab10', 8)
colors = [cmap(i) for i in range(8)]

plt.rcParams.update({'font.size': 16})

################

# Throughput for combined optimization levels

bar_width = 0.25

x = np.arange(len(["Naive",  "Semantic", "Semantic + Logical", "Semantic + Logical + Physical"]))

fig, ax = plt.subplots(figsize = (24, 12), dpi=200)

ax.axhline(30, ls="--", zorder=0, alpha=0.5, lw=1, c="gray")

for i in [False, True]:
    df_quantized = data_df[data_df["Quantized"] == i].groupby(["Optimization Level"], as_index=False).agg({
        "Mean Throughput (System)" : "mean"
    })
    
    bars = ax.bar(x + ((-1)**(not i) * bar_width/2), [df_quantized[df_quantized["Optimization Level"] == opt]["Mean Throughput (System)"].values[0] for opt in  ["Naive",  "Semantic", "Semantic + Logical", "Semantic + Logical + Physical"]], width=bar_width, label="Quantized" if i else "Non-Quantized", color=colors[i])

    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 0.5,                # offset above bar
            f"{height:.2f}",
            ha='center', va='bottom'
        )

ax.set_xticks(x)
ax.set_xticklabels(["Naive",  "Semantic", "Semantic + Logical", "Semantic + Logical + Physical"])

plt.title("System Throughput Quantized vs Non-Quantized (Topic: All)")
plt.xlabel("Optimization Level")
plt.ylabel("Mean Throughput of System (FPS)")
plt.legend()
plt.savefig("plots/quantization_system_throughput_all.png", bbox_inches='tight', pad_inches=0.1, dpi=300)


for topic in data_df["Topic"].unique():
    bar_width = 0.25

    x = np.arange(len(["Naive",  "Semantic", "Semantic + Logical", "Semantic + Logical + Physical"]))

    fig, ax = plt.subplots(figsize = (24, 12), dpi=200)

    ax.axhline(30, ls="--", zorder=0, alpha=0.5, lw=1, c="gray")

    for i in [False, True]:
        df_quantized = data_df[(data_df["Quantized"] == i) & (data_df["Topic"] == topic)].groupby(["Optimization Level"], as_index=False).agg({
            "Mean Throughput (System)" : "mean"
        })
        
        bars = ax.bar(x + ((-1)**(not i) * bar_width/2), [df_quantized[df_quantized["Optimization Level"] == opt]["Mean Throughput (System)"].values[0] for opt in  ["Naive",  "Semantic", "Semantic + Logical", "Semantic + Logical + Physical"]], width=bar_width, label="Quantized" if i else "Non-Quantized", color=colors[i])

        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height + 0.5,                # offset above bar
                f"{height:.2f}",
                ha='center', va='bottom'
            )

    ax.set_xticks(x)
    ax.set_xticklabels(["Naive",  "Semantic", "Semantic + Logical", "Semantic + Logical + Physical"])

    plt.title(f"System Throughput Quantized vs Non-Quantized (Topic: {topic})")
    plt.xlabel("Optimization Level")
    plt.ylabel("Mean Throughput of System (FPS)")
    plt.legend()
    plt.savefig(f"plots/quantization_system_throughput_{topic}.png", bbox_inches='tight', pad_inches=0.1, dpi=300)

################

bar_width = 0.25

x = np.arange(len(["Naive",  "Semantic", "Semantic + Logical", "Semantic + Logical + Physical"]))

fig, ax = plt.subplots(figsize = (24, 12), dpi=200)

ax.axhline(30, ls="--", zorder=0, alpha=0.5, lw=1, c="gray")

for i in [False, True]:
    df_quantized = data_df[data_df["Quantized"] == i].groupby(["Optimization Level"], as_index=False).agg({
        "Mean Throughput (LLM)" : "mean"
    })
    
    bars = ax.bar(x + ((-1)**(not i) * bar_width/2), [df_quantized[df_quantized["Optimization Level"] == opt]["Mean Throughput (LLM)"].values[0] for opt in  ["Naive",  "Semantic", "Semantic + Logical", "Semantic + Logical + Physical"]], width=bar_width, label="Quantized" if i else "Non-Quantized", color=colors[i])

    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 0.5,                # offset above bar
            f"{height:.2f}",
            ha='center', va='bottom'
        )

ax.set_xticks(x)
ax.set_xticklabels(["Naive",  "Semantic", "Semantic + Logical", "Semantic + Logical + Physical"])

plt.title("LLM Throughput Quantized vs Non-Quantized (Topic: All)")
plt.xlabel("Optimization Level")
plt.ylabel("Mean Throughput of LLM (FPS)")
plt.legend()
plt.savefig("plots/quantization_llm_throughput_all.png", bbox_inches='tight', pad_inches=0.1, dpi=300)


for topic in data_df["Topic"].unique():
    bar_width = 0.25

    x = np.arange(len(["Naive",  "Semantic", "Semantic + Logical", "Semantic + Logical + Physical"]))

    fig, ax = plt.subplots(figsize = (24, 12), dpi=200)

    ax.axhline(30, ls="--", zorder=0, alpha=0.5, lw=1, c="gray")

    for i in [False, True]:
        df_quantized = data_df[(data_df["Quantized"] == i) & (data_df["Topic"] == topic)].groupby(["Optimization Level"], as_index=False).agg({
            "Mean Throughput (LLM)" : "mean"
        })
        
        bars = ax.bar(x + ((-1)**(not i) * bar_width/2), [df_quantized[df_quantized["Optimization Level"] == opt]["Mean Throughput (LLM)"].values[0] for opt in  ["Naive",  "Semantic", "Semantic + Logical", "Semantic + Logical + Physical"]], width=bar_width, label="Quantized" if i else "Non-Quantized", color=colors[i])

        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height + 0.5,                # offset above bar
                f"{height:.2f}",
                ha='center', va='bottom'
            )

    ax.set_xticks(x)
    ax.set_xticklabels(["Naive",  "Semantic", "Semantic + Logical", "Semantic + Logical + Physical"])

    plt.title(f"LLM Throughput Quantized vs Non-Quantized (Topic: {topic})")
    plt.xlabel("Optimization Level")
    plt.ylabel("Mean Throughput of LLM (FPS)")
    plt.legend()
    plt.savefig(f"plots/quantization_llm_throughput_{topic}.png", bbox_inches='tight', pad_inches=0.1, dpi=300)
