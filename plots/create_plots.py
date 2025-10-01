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
    #"Qwen2.5-VL-3B-Instruct" : "10-10/2025_09_22_14_33_12",
    #"Qwen2.5-VL-3B-Instruct-quantized.w8a8" : "10-10/2025_09_22_13_57_01"
    "Test" : "5-5/2025_09_30_10_52_49"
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
    "Mean Throughput" : [],
    "Mean Accuracy" : [],
    "Mean F1 Score" : []
}

for model in models.keys():
    print(model)
    for topic_path in glob.glob(f"results/{model}/*/{models[model]}"):
        topic = topic_path.split("/")[2]

        print(f"  {topic}")

        for query_path in glob.glob(f"{topic_path}/*"):
            query = query_path.split("/")[-1].replace(".txt", "")

            # REMOVE!!!!!!!!
            if not query.startswith("top_3_actions"):
                continue


            print(f"    {query}")

            df_query = pd.read_json(query_path, lines=True)

            TP, TN, FP, FN, ACC, P, R, F1 = query_metrics["_".join(query.split("_")[:-1])](df_query)
            print(f"      {TP, TN, FP, FN, ACC, P, R, F1}")

            #data["Model"].append(model)
            #data["Optimization Level"].append(query.split("_")[-1])
            #data["Topic"].append(topic)
            #data["Query"].append("_".join(query.split("_")[:-1]))
            #data["Mean Throughput"].append(1 / df_query['LLM Latency'].mean())
            #data["Mean Accuracy"].append(ACC)
            #data["Mean F1 Score"].append(F1)
    
    print("")

data_df = pd.DataFrame(data)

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

#data_df["Optimization Level"] = data_df["Optimization Level"].apply(lambda x : rename_opt_level(x))
#
#symbols = ["x", "o", "v", "s", "p", "*", "h", "^"]
#cmap = cm.get_cmap('tab10', 8)
#colors = [cmap(i) for i in range(8)]
#
#################
#
## Throughput - Naive vs. Fully Optimized
#
#fig, ax = plt.subplots(figsize = (20, 10), dpi=200)
#
#ax.axhline(20, ls="--", zorder=0, alpha=0.5, lw=1, c="gray")
#
#
## Scatter plot for every model and optimization
#
#df_reduced = data_df[data_df["Optimization Level"].isin(["Naive", "Semantic + Logical + Physical"])]
#df_reduced = df_reduced.groupby(["Optimization Level"], as_index=False).agg({
#    "Mean Throughput" : "mean"
#})
#
#ax.bar(df_reduced["Optimization Level"], df_reduced["Mean Throughput"])
#
#plt.xlabel("Optimization Level")
#plt.ylabel("Mean Throughput (FPS)")
#plt.savefig("plots/throughput_naive_fully_optimized.png", bbox_inches='tight', pad_inches=0.1, dpi=300)
#
#################
#
## Throughput for combined optimization levels
#
#bar_width = 0.35
#
#x = np.arange(len(["Naive",  "Semantic", "Semantic + Logical", "Semantic + Logical + Physical"]))
#
#fig, ax = plt.subplots(figsize = (20, 10), dpi=200)
#
#ax.axhline(20, ls="--", zorder=0, alpha=0.5, lw=1, c="gray")
#
#
#for i, topic in enumerate(data_df["Topic"].unique()):
#    df_topic = data_df[data_df["Topic"] == topic].groupby(["Optimization Level"], as_index=False).agg({
#        "Mean Throughput" : "mean"
#    })
#
#    ax.bar(x - (-1)**i * bar_width / 2, [df_topic[df_topic["Optimization Level"] == opt]["Mean Throughput"].values[0] for opt in  ["Naive",  "Semantic", "Semantic + Logical", "Semantic + Logical + Physical"]], width=bar_width, label=topic, color=colors[i])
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
#
## Color = Model
## Shape = Optimization Level
#
#fig, ax = plt.subplots(figsize = (20, 10), dpi=200)
#
## Line for average throughput per optimization level
#for opt in ["Naive",  "Semantic", "Semantic + Logical", "Semantic + Logical + Physical"]:
#    model_df = data_df[(data_df["Optimization Level"] == opt)]
#    ax.axhline(data_df[(data_df["Optimization Level"] == opt)]["Mean Throughput"].mean(), ls="--", zorder=0, alpha=0.5, lw=1, c="gray")
#    ax.text(x=(data_df["Mean Accuracy"].min()), y=data_df[(data_df["Optimization Level"] == opt)]["Mean Throughput"].mean() + 0.5, s=opt, color='gray', fontsize=10, ha='left')
## Scatter plot for every model and optimization
#for i,model in enumerate(data_df["Model"].unique()):
#    for ii,opt in enumerate(["Naive",  "Semantic", "Semantic + Logical", "Semantic + Logical + Physical"]):
#        model_df = data_df[(data_df["Model"] == model) & (data_df["Optimization Level"] == opt)]
#        ax.scatter(x=model_df["Mean Accuracy"], y=model_df["Mean Throughput"], c=colors[i], marker=symbols[ii], s=100)
#
## Legends
#model_legend_handles = [
#    Line2D([], [], color=colors[i], marker='o', linestyle='None', markersize=10, label=model)
#    for i, model in enumerate(data_df["Model"].unique())
#]
#
## Create legend for optimization levels (markers)
#opt_legend_handles = [
#    Line2D([], [], color='black', marker=symbols[i], linestyle='None', markersize=10, label=opt)
#    for i, opt in enumerate(["Naive",  "Semantic", "Semantic + Logical", "Semantic + Logical + Physical"])
#]
#
## Add both legends
#legend1 = ax.legend(handles=model_legend_handles, title="Model",
#                    loc='upper center', bbox_to_anchor=(0.25, -0.1), ncol=3)
#legend2 = ax.legend(handles=opt_legend_handles, title="Optimization Level",
#                    loc='upper center', bbox_to_anchor=(0.75, -0.1), ncol=2)
#plt.gca().add_artist(legend1)  # Add first legend manually so it doesn't get overwritten
#
#
#plt.xlabel("Mean Accuracy (%)")
#plt.ylabel("Mean Throughput (FPS)")
#plt.savefig("plots/accuracy_vs_throughput.png", bbox_inches='tight', pad_inches=0.1, dpi=300)
#
#################
#
## Color = Model
## Shape = Optimization Level
#
#fig, ax = plt.subplots(figsize = (20, 10), dpi=200)
#
## Line for average throughput per optimization level
#for opt in ["Naive",  "Semantic", "Semantic + Logical", "Semantic + Logical + Physical"]:
#    model_df = data_df[(data_df["Optimization Level"] == opt)]
#    ax.axhline(data_df[(data_df["Optimization Level"] == opt)]["Mean Throughput"].mean(), ls="--", zorder=0, alpha=0.5, lw=1, c="gray")
#    ax.text(x=(data_df["Mean F1 Score"].min()), y=data_df[(data_df["Optimization Level"] == opt)]["Mean Throughput"].mean() + 0.5, s=opt, color='gray', fontsize=10, ha='left')
## Scatter plot for every model and optimization
#for i,model in enumerate(data_df["Model"].unique()):
#    for ii,opt in enumerate(["Naive",  "Semantic", "Semantic + Logical", "Semantic + Logical + Physical"]):
#        model_df = data_df[(data_df["Model"] == model) & (data_df["Optimization Level"] == opt)]
#        ax.scatter(x=model_df["Mean F1 Score"], y=model_df["Mean Throughput"], c=colors[i], marker=symbols[ii], s=100)
#
## Legends
#model_legend_handles = [
#    Line2D([], [], color=colors[i], marker='o', linestyle='None', markersize=10, label=model)
#    for i, model in enumerate(data_df["Model"].unique())
#]
#
## Create legend for optimization levels (markers)
#opt_legend_handles = [
#    Line2D([], [], color='black', marker=symbols[i], linestyle='None', markersize=10, label=opt)
#    for i, opt in enumerate(["Naive",  "Semantic", "Semantic + Logical", "Semantic + Logical + Physical"])
#]
#
## Add both legends
#legend1 = ax.legend(handles=model_legend_handles, title="Model",
#                    loc='upper center', bbox_to_anchor=(0.25, -0.1), ncol=3)
#legend2 = ax.legend(handles=opt_legend_handles, title="Optimization Level",
#                    loc='upper center', bbox_to_anchor=(0.75, -0.1), ncol=2)
#plt.gca().add_artist(legend1)  # Add first legend manually so it doesn't get overwritten
#
#
#plt.xlabel("Mean F1 Score (%)")
#plt.ylabel("Mean Throughput (FPS)")
#plt.savefig("plots/f1_vs_throughput.png", bbox_inches='tight', pad_inches=0.1, dpi=300)