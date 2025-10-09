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
print(data_df["Mean Accuracy"])

# Pivot to align physical and naive accuracies by query
acc_diff = (
    data_df.pivot_table(
        index="Query",
        columns="Optimization Level",
        values="Mean Accuracy"
    )
    .assign(Accuracy_Difference=lambda x: x["naive"] - x["physical"])
    .reset_index()[["Query", "Accuracy_Difference"]]
)

# Compute summary statistics
mean_diff = acc_diff["Accuracy_Difference"].mean()
median_diff = acc_diff["Accuracy_Difference"].median()

# Display results
print(acc_diff)
print(f"\nMean Accuracy Difference: {mean_diff:.4f}")
print(f"Median Accuracy Difference: {median_diff:.4f}")
