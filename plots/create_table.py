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
    "Table" : "*/10-10",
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
    "Mean F1 Score" : [],
    "Mean Precision" : [],
    "Mean Recall" : []
}


for model in models.keys():
    print(model)
    for topic_path in glob.glob(f"results/{model}/{models[model]}"):
        topic = topic_path.split("/")[2]

        print(topic)
        for query_path in sorted(glob.glob(f"{topic_path}/*")):
            query = query_path.split("/")[-1].replace(".txt", "")
            if query.startswith("red_ford"):
                continue

            df_query = pd.read_json(query_path, lines=True)

            if len(df_query) == 0:
                print(f"    {query}")
                continue

            TP, TN, FP, FN, ACC, P, R, F1 = query_metrics["_".join(query.split("_")[:-1])](df_query)
            latency = df_query["Frame Latency"]

            if topic == "tollbooth":
                if df_query["Frame Latency"].dtype != "float64":
                    latency = df_query["Frame Latency"].apply(lambda x: np.mean(x))

            if topic == "volleyball" and not query.startswith("spiking_notification"):

                df_query["Window Frames"] = df_query["Processed Frames"] + df_query["Error Frames"]

                if "Skipped Frames" in df_query.columns:
                    df_query["Window Frames"] = df_query["Window Frames"] + df_query["Skipped Frames"]

                latency = df_query["Frame Latency"] / df_query["Window Frames"]
            

            data["Model"].append(model)
            data["Optimization Level"].append(query.split("_")[-1])
            data["Topic"].append(topic)
            data["Query"].append("_".join(query.split("_")[:-1]))
            data["Mean Throughput"].append(1 / latency.mean())
            data["Mean Accuracy"].append(ACC)
            data["Mean F1 Score"].append(F1)
            data["Mean Precision"].append(P)
            data["Mean Recall"].append(R)
            """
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
                """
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

data_df["Optimization Level"] = data_df["Optimization Level"].apply(lambda x : rename_opt_level(x))


naive_df = data_df[data_df["Optimization Level"] == "Naive"].copy()

# Rows: Queries, Columns: FPS 

grouped_df = data_df.sort_values(by=(["Query", "Model", "Optimization Level"])).groupby(["Query", "Model"], as_index=False).agg({
    "Mean Throughput": list,
})

# Remove any query that doesn't have information about the naive version
grouped_df = grouped_df[grouped_df["Mean Throughput"].apply(lambda x: len(x) == 4)]

grouped_df[["Naive TP", "Semantic TP", "Semantic + Logical TP", "Semantic + Logical + Physical TP"]] = grouped_df["Mean Throughput"].apply(lambda x: pd.Series(x))
grouped_df.to_csv("insepct.csv", index=False)
# Select one model for now
#grouped_df = grouped_df[grouped_df["Model"].isin(["Qwen2.5-VL-3B-Instruct"])]

# Compute the speedups in percent
for opt in ["Semantic", "Semantic + Logical", "Semantic + Logical + Physical"]:
    grouped_df[f"{opt}"] = grouped_df.apply(lambda x : (x[f"{opt} TP"] / x["Naive TP"]) * 100, axis=1) 

# Define the optimization levels in the desired order
opt_levels = ["Semantic", "Semantic + Logical", "Semantic + Logical + Physical"]
"""
# Compute ratios relative to the previous level (using base TP values)
for i, opt in enumerate(opt_levels):
    if i == 0:
        # First ratio: Semantic / Naive
        grouped_df[f"{opt} Ratio"] = (grouped_df[f"{opt} TP"] / grouped_df["Naive TP"]) * 100
    else:
        prev_opt = opt_levels[i - 1]
        grouped_df[f"{opt} Ratio"] = (grouped_df[f"{opt} TP"] / grouped_df[f"{prev_opt} TP"]) * 100
"""
result = {
    "Model": [],
    "Optimization Level": [],
    "Min" : [],
    "Avg" : [],
    "Max" : []
}

for model in models.keys():
    model_df = grouped_df[grouped_df["Model"] == model]
    for opt in "Semantic", "Semantic + Logical", "Semantic + Logical + Physical":
        result["Model"].append(model)
        result["Optimization Level"].append(opt)
        result["Min"].append(model_df[f"{opt}"].min())
        result["Avg"].append(model_df[f"{opt}"].median())
        result["Max"].append(model_df[f"{opt}"].max())

pd.DataFrame(result).to_csv("plots/results_table.csv", index=False)
