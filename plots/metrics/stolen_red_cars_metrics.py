def get_metrics(df):
    results_df = df.copy()

    results_df["Plate"] = results_df["Result"].apply(lambda x : x["plate"].replace(",", "").strip())
    results_df["Brand"] = results_df["Result"].apply(lambda x : x["brand"].replace(",", "").strip())
    results_df["Color"] = results_df["Result"].apply(lambda x : x["color"].replace(",", "").strip())

    pred_df = results_df[["Plate","Color"]] #For running example we don't need brand  
    pred_df.loc[pred_df["Color"].isin(["NO", "SKIPPED"]), "Color"] = "EMPTY"

    pred_list = pred_df.astype(str).values.tolist() #convert DF to list of strings, easier for needed logic

    ground_truth_df = results_df.copy()

    ground_truth_df["Plate"] = ground_truth_df["Ground Truth"].apply(lambda x : x["plate"].replace(",", "").strip())
    ground_truth_df["Brand"] = ground_truth_df["Ground Truth"].apply(lambda x : x["brand"].replace(",", "").strip())
    ground_truth_df["Color"] = ground_truth_df["Ground Truth"].apply(lambda x : x["color"].replace(",", "").strip())

    ground_truth_df = ground_truth_df[["Plate", "Color"]] #For running example we don't need brand
    ground_truth_df = ground_truth_df.fillna("EMPTY")
    ground_truth_df = ground_truth_df.replace("", "EMPTY")


    ground_truth_list = ground_truth_df.astype(str).values.tolist() #convert DF to list of strings, easier for needed logic

    for i in range(len(ground_truth_list)):
        if ground_truth_list[i][1] != "RED": 
            ground_truth_list[i][1] = "OTHER" #coherent with the prediction dataset
        ground_truth_list[i][1] = ground_truth_list[i][1].upper()

    #True positives, true negatives, false positives, false negatives
    TP = 0
    TN = 0 
    FP = 0 
    FN = 0 
    start_idx = 0 #start index of contiguous group of frames (e.g. N frames that represent the same car)
    end_idx = 1 #end index of contiguous group of frames

    while start_idx < len(ground_truth_list):
        while end_idx < len(ground_truth_list) and ground_truth_list[end_idx] == ground_truth_list[end_idx-1]: #find contiguous subgroup of frames representing the same thing
            end_idx = end_idx+1
        found = False
        if ground_truth_list[start_idx][1] != "RED" or not ground_truth_list[start_idx][0].startswith("MTT"): #not a red car that starts with our pattern
            for i in range(start_idx, end_idx): #end_idx excluded because it contains the start of the next subgroup or the end of the file
                # we now iterate the prediction dataset and see if we made false positives in this subgroup
                if pred_list[i][1] == "RED" and pred_list[i][0].startswith("MTT"):
                    FP = FP+1
                    found = True #we only count one mistake for the whole sequence, as if all the consecutive frames were a single information
                    break
            if not found: #if we did not find a false positive, we correctly classified a true negative
                TN = TN + 1
        else: #red car that starts with our pattern
            for i in range(start_idx, end_idx): #check if we made a false negative (i.e. we NEVER reported such car)
                if pred_list[i][1] == "RED" and pred_list[i][0].startswith("MTT"):
                    TP = TP + 1
                    found = True
                    break #We notified at least once of the car, we exit
            if not found: #We never notified about the red car.. false negative
                FN = FN+1 
        start_idx = end_idx
        end_idx = end_idx+1

    ACC = (TP + TN) / (TP + TN + FP + FN)
    P = TP / (TP + FP) if (TP + FP) != 0 else 0
    R = TP / (TP + FN) if (TP + FN) != 0 else 0
    F1 = 2 * (P * R) / (P + R) if (P+R) != 0 else 0

    return TP, TN, FP, FN, ACC,P,R, F1
