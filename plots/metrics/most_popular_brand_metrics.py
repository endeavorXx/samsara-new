def get_max(data): 
    res = {}
    for dic in data: 
        brand = dic["brand"].strip().replace(",", "")
        if brand == "":
            continue

        if brand in res:
            res[brand] += 1

        else:
            res[brand] = 1
    
    if len(res) == 0:
        return ""
    
    return max(res, key=res.get, default=None) 

def get_metrics(df):
    results_df = df.copy()

    results_df["Brand"] = results_df["Result"]

    pred_df = results_df[["Brand"]] #For running example we don't need brand  
    pred_df = pred_df.fillna("EMPTY")
    pred_df = pred_df.replace("", "EMPTY")

    pred_list = pred_df.astype(str).values.tolist() #convert DF to list of strings, easier for needed logic

    ground_truth_df = results_df.copy()

    ground_truth_df["Brand"] = ground_truth_df["Ground Truth"].apply(lambda x : get_max(x))

    ground_truth_df = ground_truth_df[["Brand"]] #For running example we don't need brand
    ground_truth_df = ground_truth_df.fillna("EMPTY")
    ground_truth_df = ground_truth_df.replace("", "EMPTY")


    ground_truth_list = ground_truth_df.astype(str).values.tolist() #convert DF to list of strings, easier for needed logic

    correct = 0
    total = 0


    for i in range(len(ground_truth_list)):
        if ground_truth_list[i] == pred_list[i]:
            correct +=1
        
        total += 1

    ACC = correct/total 

    return 0,0,0,0,ACC,0,0,0
