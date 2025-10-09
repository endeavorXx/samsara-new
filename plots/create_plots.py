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
   # "Qwen2.5-VL-3B-Instruct" : "2025_10_03_06_06_39/*/10-10",
    "Qwen2.5-VL-3B-Instruct-quantized.w8a8" : "2025_10_02_15_59_48/*/10-10",
   # "Qwen2.5-VL-7B-Instruct" : "2025_10_01_19_49_33/*/10-10",
   # "Qwen2.5-VL-7B-Instruct-quantized.w8a8" : "2025_10_02_06_43_33/*/10-10",
   # "Qwen2.5-VL-72B-Instruct" : "2025_10_04_08_40_00/*/10-10",
   # "Qwen2.5-VL-72B-Instruct-quantized.w8a8" : "2025_10_03_16_33_44/*/10-10",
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
  #  "red_ford_plates" : red_ford_plates_metrics.get_metrics,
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

            #if not query.startswith("top_3_actions"):
            #    continue

            if query.startswith("red_ford"):
                continue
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

plt.rcParams.update({'font.size': 24})

################

# Throughput - Naive vs. Fully Optimized

fig, ax = plt.subplots(figsize = (10, 7), dpi=200)

ax.axhline(30, ls="--", zorder=0, alpha=0.5, lw=1, c="gray")


# Scatter plot for every model and optimization

df_reduced = data_df[data_df["Optimization Level"].isin(["Naive", "Semantic + Logical + Physical"])]
df_reduced = df_reduced.groupby(["Optimization Level"], as_index=False).agg({
    "Mean Throughput" : "mean"
})
x_labels = np.where(df_reduced["Optimization Level"] == "Naive", "Naive", "Samsara")
bars = ax.bar(x_labels, df_reduced["Mean Throughput"])

for bar in bars:
    height = bar.get_height()
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        height + 0.5,                # offset above bar
        f"{height:.2f}",
        ha='center', va='bottom'
    )

plt.xlabel("Optimization Level")
plt.ylabel("Mean Throughput (FPS)")
plt.savefig("plots/throughput_naive_fully_optimized.png", bbox_inches='tight', pad_inches=0.1, dpi=300)


# Scatter plot for every model and optimization (running_example only)

fig, ax = plt.subplots(figsize = (10, 7), dpi=200)

ax.axhline(30, ls="--", zorder=0, alpha=0.5, lw=1, c="gray")

df_reduced = data_df[(data_df["Optimization Level"].isin(["Naive", "Semantic + Logical + Physical"])) & (data_df["Topic"] == "running_example")]
df_reduced = df_reduced.groupby(["Optimization Level"], as_index=False).agg({
    "Mean Throughput" : "mean"
})
x_labels = np.where(df_reduced["Optimization Level"] == "Naive", "Naive", "Samsara")
bars = ax.bar(x_labels, df_reduced["Mean Throughput"])
bars[1].set_color(colors[1])
y_ticks = plt.yticks()[0]
new_ticks = list(y_ticks)+[60]
plt.yticks(new_ticks)
for bar in bars:
    height = bar.get_height()
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        height + 0.5,                # offset above bar
        f"{height:.2f}",
        ha='center', va='bottom'
    )

plt.xlabel("Approach")
plt.ylabel("Throughput (FPS)")
plt.savefig("plots/fig-1-plot.png", bbox_inches='tight', pad_inches=0.1, dpi=300)

################

# Throughput for combined optimization levels

bar_width = 0.25

x = np.arange(len(["Naive",  "Semantic", "Semantic + Logical", "Semantic + Logical + Physical"]))

fig, ax = plt.subplots(figsize = (24, 12), dpi=200)

ax.axhline(30, ls="--", zorder=0, alpha=0.5, lw=1, c="gray")


for i, topic in enumerate(data_df["Topic"].unique()):
    df_topic = data_df[data_df["Topic"] == topic].groupby(["Optimization Level"], as_index=False).agg({
        "Mean Throughput" : "mean"
    })

    bars = ax.bar(x + (i - 1) * bar_width, [df_topic[df_topic["Optimization Level"] == opt]["Mean Throughput"].values[0] for opt in  ["Naive",  "Semantic", "Semantic + Logical", "Semantic + Logical + Physical"]], width=bar_width, label=topic, color=colors[i])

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

plt.xlabel("Optimization Level")
plt.ylabel("Mean Throughput (FPS)")
plt.legend()
plt.savefig("plots/throughput_every_level_accumulated.png", bbox_inches='tight', pad_inches=0.1, dpi=300)

################

# Color = Model
# Shape = Optimization Level
queries = data_df["Query"].unique().tolist()
fig, ax = plt.subplots(figsize = (24, 12), dpi=200)

# Line for average throughput per optimization level
for opt in ["Naive",  "Semantic", "Semantic + Logical", "Semantic + Logical + Physical"]:
    model_df = data_df[(data_df["Optimization Level"] == opt)]
    ax.axhline(data_df[(data_df["Optimization Level"] == opt)]["Mean Throughput"].mean(), ls="--", zorder=0, alpha=0.5, lw=1, c="gray")
    ax.text(x=(data_df["Mean Accuracy"].min()), y=data_df[(data_df["Optimization Level"] == opt)]["Mean Throughput"].mean() + 0.5, s=opt, color='gray', ha='left')
# Scatter plot for every model and optimization
for i,model in enumerate(data_df["Model"].unique()):
    for ii,opt in enumerate(["Naive",  "Semantic", "Semantic + Logical", "Semantic + Logical + Physical"]):
        model_df = data_df[(data_df["Model"] == model) & (data_df["Optimization Level"] == opt)]
        ax.scatter(x=model_df["Mean Accuracy"], y=model_df["Mean Throughput"], c=colors[i], marker=symbols[ii], s=100)

# Legends
model_legend_handles = [
    Line2D([], [], color=colors[i], marker='o', linestyle='None', markersize=10, label=model)
    for i, model in enumerate(data_df["Model"].unique())
]

# Create legend for optimization levels (markers)
opt_legend_handles = [
    Line2D([], [], color='black', marker=symbols[i], linestyle='None', markersize=10, label=opt)
    for i, opt in enumerate(["Naive",  "Semantic", "Semantic + Logical", "Semantic + Logical + Physical"])
]

fig.legend(
    handles=model_legend_handles + opt_legend_handles,
    title="Legend (Color = Model, Shape = Optimisation Level)\n",
    loc='lower center',
    bbox_to_anchor=(0.5, -0.1),
    ncol=4
)

plt.xlabel("Mean Accuracy (%)")
plt.ylabel("Mean Throughput (FPS)")

#plt.subplots_adjust(bottom=0.18)
plt.savefig("plots/accuracy_vs_throughput.png", bbox_inches='tight', pad_inches=0.1, dpi=200)

################

# Color = Model
# Shape = Optimization Level

fig, ax = plt.subplots(figsize = (24, 12), dpi=200)

# Line for average throughput per optimization level
for opt in ["Naive",  "Semantic", "Semantic + Logical", "Semantic + Logical + Physical"]:
    model_df = data_df[(data_df["Optimization Level"] == opt)]
    ax.axhline(data_df[(data_df["Optimization Level"] == opt)]["Mean Throughput"].mean(), ls="--", zorder=0, alpha=0.5, lw=1, c="gray")
    ax.text(x=(data_df["Mean F1 Score"].min()), y=data_df[(data_df["Optimization Level"] == opt)]["Mean Throughput"].mean() + 0.5, s=opt, color='gray', fontsize=10, ha='left')
# Scatter plot for every model and optimization
for i,model in enumerate(data_df["Model"].unique()):
    for ii,opt in enumerate(["Naive",  "Semantic", "Semantic + Logical", "Semantic + Logical + Physical"]):
        model_df = data_df[(data_df["Model"] == model) & (data_df["Optimization Level"] == opt)]
        ax.scatter(x=model_df["Mean F1 Score"], y=model_df["Mean Throughput"], c=colors[i], marker=symbols[ii], s=100)

# Legends
model_legend_handles = [
    Line2D([], [], color=colors[i], marker='o', linestyle='None', markersize=10, label=model)
    for i, model in enumerate(data_df["Model"].unique())
]

# Create legend for optimization levels (markers)
opt_legend_handles = [
    Line2D([], [], color='black', marker=symbols[i], linestyle='None', markersize=10, label=opt)
    for i, opt in enumerate(["Naive",  "Semantic", "Semantic + Logical", "Semantic + Logical + Physical"])
]

# Add both legends
legend1 = ax.legend(handles=model_legend_handles, title="Model",
                    loc='upper center', bbox_to_anchor=(0.25, -0.1), ncol=3)
legend2 = ax.legend(handles=opt_legend_handles, title="Optimization Level",
                    loc='upper center', bbox_to_anchor=(0.75, -0.1), ncol=2)
plt.gca().add_artist(legend1)  # Add first legend manually so it doesn't get overwritten


plt.xlabel("Mean F1 Score (%)")
plt.ylabel("Mean Throughput (FPS)")
plt.savefig("plots/f1_vs_throughput.png", bbox_inches='tight', pad_inches=0.1, dpi=300)


## Accuracies per query
queries = data_df["Query"].unique().tolist()

opt_levels = ["Naive", "Semantic + Logical + Physical"]
# Create color palette for queries
cmap = cm.get_cmap('tab10', 13)
colors = [cmap(i) for i in range(13)]
colors = colors * (len(queries) // len(colors) + 1)  # repeat if needed

symbols = ["x", "o"]
fig, ax = plt.subplots(figsize=(24, 12), dpi=200)

# Plot average throughput lines per optimization level
for opt in opt_levels:
    mean_throughput = data_df[data_df["Optimization Level"] == opt]["Mean Throughput"].mean()
    ax.axhline(mean_throughput, ls="--", zorder=0, alpha=0.5, lw=1, c="gray")
    ax.text(
        x=data_df["Mean Accuracy"].min(),
        y=mean_throughput + 0.5,
        s=opt,
        color='gray',
        ha='left'
    )

# Scatter plot for each query and chosen optimization levels
for i, query in enumerate(queries):
    for ii, opt in enumerate(opt_levels):
        query_df = data_df[(data_df["Query"] == query) & (data_df["Optimization Level"] == opt)]
        ax.scatter(
            x=query_df["Mean Accuracy"],
            y=query_df["Mean Throughput"],
            c=[colors[i]],
            marker=symbols[ii],
            s=120
        )

# Legends
query_legend_handles = [
    Line2D([], [], color=colors[i], marker='o', linestyle='None', markersize=10, label=query)
    for i, query in enumerate(queries)
]

opt_legend_handles = [
    Line2D([], [], color='black', marker=symbols[i], linestyle='None', markersize=10, label=opt)
    for i, opt in enumerate(opt_levels)
]

fig.legend(
    handles=query_legend_handles + opt_legend_handles,
    title="Legend (Color = Query, Shape = Optimisation Level)\n",
    loc='center left',
    bbox_to_anchor=(1.02, 0.5),
    ncol=1,
    frameon=False
)

plt.tight_layout(rect=[0, 0, 0.85, 1])  # leave room on the right for the legend


plt.xlabel("Mean Accuracy (%)")
plt.ylabel("Mean Throughput (FPS)")
plt.savefig("plots/mytest.png", bbox_inches='tight', pad_inches=0.1, dpi=200)
