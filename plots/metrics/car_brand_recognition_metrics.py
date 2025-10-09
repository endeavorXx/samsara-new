def get_metrics(df):
    results_df = df.copy()

    results_df["Brand"] = results_df["Result"].apply(lambda x : x["brand"].replace(",", "").strip())

    pred_df = results_df[["Brand"]] #For running example we don't need brand  

    pred_list = pred_df.astype(str).values.tolist() #convert DF to list of strings, easier for needed logic

    ground_truth_df = results_df.copy()

    ground_truth_df["Brand"] = ground_truth_df["Ground Truth"].apply(lambda x : x["brand"].replace(",", "").strip())

    ground_truth_df = ground_truth_df[["Brand"]] #For running example we don't need brand
    ground_truth_df = ground_truth_df.fillna("EMPTY")
    ground_truth_df = ground_truth_df.replace("", "EMPTY")


    ground_truth_list = ground_truth_df.astype(str).values.tolist() #convert DF to list of strings, easier for needed logic

    start_idx = 0 #start index of contiguous group of frames (e.g. N frames that represent the same car)
    end_idx = 1 #end index of contiguous group of frames

    correct = 0
    num_groups = 0
    while start_idx < len(ground_truth_list):
        while end_idx < len(ground_truth_list) and ground_truth_list[end_idx] == ground_truth_list[end_idx-1]: #find contiguous subgroup of frames representing the same thing
            end_idx = end_idx+1
        num_groups+=1
        brand = ground_truth_list[start_idx]
        for i in range(start_idx, end_idx): #end_idx excluded because it contains the start of the next subgroup or the end of the file
            if pred_list[i] == brand:   
                correct +=1 
                break
        start_idx = end_idx
        end_idx = end_idx+1

    ACC = correct/num_groups 
    
    return 0,0,0,0,ACC,0,0,0
