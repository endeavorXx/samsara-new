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
#    "Qwen2.5-VL-3B-Instruct" : "2025_10_03_06_06_39/*/10-10",
    "Qwen2.5-VL-3B-Instruct-quantized.w8a8" : "2025_10_02_15_59_48/*/10-10",
#    "Qwen2.5-VL-7B-Instruct" : "2025_10_01_19_49_33/*/10-10",
#    "Qwen2.5-VL-7B-Instruct-quantized.w8a8" : "2025_10_02_06_43_33/*/10-10",
#    "Qwen2.5-VL-72B-Instruct" : "2025_10_04_08_40_00/*/10-10",
#    "Qwen2.5-VL-72B-Instruct-quantized.w8a8" : "2025_10_03_16_33_44/*/10-10",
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
    "Mean Throughput" : [],
    "Mean Accuracy" : [],
    "Mean F1 Score" : [],
    "Mean Precision" : [],
    "Mean Recall" : []
}


for model in models.keys():
    print(model)
    for topic_path in glob.glob(f"results/{model}/{models[model]}"):
        topic = topic_path.split("/")[3]
    
        print(f"  {topic}")

        for query_path in sorted(glob.glob(f"{topic_path}/*")):
            query = query_path.split("/")[-1].replace(".txt", "")
            if query.startswith("red_ford"):
                continue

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

            latency = df_query["Frame Latency"]

            if topic == "tollbooth":
                if df_query["Frame Latency"].dtype != "float64":
                    latency = df_query["Frame Latency"].apply(lambda x: np.mean(x))

            if topic == "volleyball" and not query.startswith("spiking_notification"):

                df_query["Window Frames"] = df_query["Processed Frames"] + df_query["Error Frames"]

                if "Skipped Frames" in df_query.columns:
                    df_query["Window Frames"] = df_query["Window Frames"] + df_query["Skipped Frames"]

                latency = df_query["Frame Latency"] / df_query["Window Frames"]

            
            #print(f"      Latency: {latency.mean()}")

            data["Model"].append(model)
            data["Optimization Level"].append(query.split("_")[-1])
            data["Topic"].append(topic)
            data["Query"].append("_".join(query.split("_")[:-1]))
            data["Mean Throughput"].append(1 / latency.mean())
            data["Mean Accuracy"].append(ACC)
            data["Mean F1 Score"].append(F1)
            data["Mean Precision"].append(P)
            data["Mean Recall"].append(R)

            if topic == "volleyball" and query.split("_")[-1] == "logical":
                data["Model"].append(model)
                data["Optimization Level"].append("physical")
                data["Topic"].append(topic)
                data["Query"].append("_".join(query.split("_")[:-1]))
                data["Mean Throughput"].append(1 / latency.mean())
                data["Mean Accuracy"].append(ACC)
                data["Mean F1 Score"].append(F1) 
                data["Mean Precision"].append(P)
                data["Mean Recall"].append(R)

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
plt.rcParams.update({'font.size': 25})

################

# Throughput for all queries

bar_width = 0.33

# Get all unique queries
queries = data_df["Query"].unique().tolist()

# Define the ones you want to move to the end (in your chosen order)
to_end = [
    "amount_of_jumping_players",
    "most_offensive_team",
    "spiking_notification",
    "top_3_actions",
]

# Keep all others first (preserving alphabetical order if you like)
queries_sorted = sorted([q for q in queries if q not in to_end]) + to_end
queries = queries_sorted 
print(queries)
x = np.arange(len(queries))

#x = np.arange(len(["Naive",  "Semantic", "Semantic + Logical", "Semantic + Logical + Physical"]))

fig, ax = plt.subplots(figsize = (24, 10), dpi=200)

#ax.axhline(30, ls="--", zorder=0, alpha=0.5, lw=1, c="gray")

for i, opt in enumerate(["Naive", "Semantic + Logical + Physical"]):
    df_opt = data_df[data_df["Optimization Level"] == opt].groupby(["Query"], as_index=False).agg({
        "Mean Throughput" : "mean"
    })
    bars = ax.bar(x + ((-1)**(not i) * bar_width/2), [df_opt[df_opt["Query"] == q]["Mean Throughput"].values[0] for q in  queries], width=bar_width, label=opt if opt=="Naive" else "Samsara", color=colors[i])

    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 0.5,                # offset above bar
            f"{height:.1f}",
            ha='center', va='bottom'
        )

#ax.set_xticks(x)
#ax.set_xticklabels(range(len(queries)))
print(queries)
ax.set_xticks(range(len(queries)))
ax.set_xticklabels(range(1, len(queries) + 1))
ax.tick_params(axis="x")
split_index = 9  # everything after this index is volleyball queries

# Vertical line separating the two sections
ax.axvline(split_index - 0.5, color="gray", linestyle="--", lw=1)

# Add shaded background (optional but nice visual cue)
ax.axvspan(-0.5, split_index - 0.5, color="lightgray", alpha=0.1)
ax.axvspan(split_index - 0.5, len(queries) - 0.5, color="lightblue", alpha=0.1)

# Add section labels
ax.text(split_index / 2 - 0.5, -4, "Car Queries", ha="center", va="top", fontsize=20, fontweight="bold")
ax.text(split_index + (len(queries) - split_index) / 2 - 0.5, -4, "Volleyball Queries", ha="center", va="top", fontsize=20, fontweight="bold")
y_ticks = plt.yticks()[0]
new_ticks = list(y_ticks)+[60]
plt.yticks(new_ticks)

# Ensure your x limits cover everything nicely
ax.set_xlim(-0.5, len(queries) - 0.5)
plt.xlabel("Query")
plt.ylabel("Throughput (FPS)")
plt.legend(loc="upper right", bbox_to_anchor=(0.99, 0.99))


plt.savefig("plots/throughput_every_query_every_level.png", bbox_inches='tight', pad_inches=0.1, dpi=300)


#for i, topic in enumerate(data_df["Topic"].unique()):
#    df_topic = data_df[data_df["Topic"] == topic].groupby(["Optimization Level"], as_index=False).agg({
#        "Mean Throughput" : "mean"
#    })
#
#    bars = ax.bar(x + (i - 1) * bar_width, [df_topic[df_topic["Optimization Level"] == opt]["Mean Throughput"].values[0] for opt in  ["Naive",  "Semantic", "Semantic + Logical", "Semantic + Logical + Physical"]], width=bar_width, label=topic, color=colors[i])
#
#    for bar in bars:
#        height = bar.get_height()
#        ax.text(
#            bar.get_x() + bar.get_width() / 2,
#            height + 0.5,                # offset above bar
#            f"{height:.2f}",
#            ha='center', va='bottom'
#        )
#
#ax.set_xticks(x)
#ax.set_xticklabels(["Naive",  "Semantic", "Semantic + Logical", "Semantic + Logical + Physical"])
#
#plt.xlabel("Optimization Level")
#plt.ylabel("Mean Throughput (FPS)")
#plt.legend()
#plt.savefig("plots/throughput_every_level_accumulated.png", bbox_inches='tight', pad_inches=0.1, dpi=300)
#
#################
