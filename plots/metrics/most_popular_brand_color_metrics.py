def get_max(data): 
    res = {}
    for dic in data: 
        brand_color = dic["brand"].strip().replace(",", "") + "-" + dic["color"].strip().replace(",", "")
        if brand_color == "-":
            continue

        if brand_color in res:
            res[brand_color] += 1

        else:
            res[brand_color] = 1
    
    if len(res) == 0:
        return "-"
    
    return max(res, key=res.get, default=None) 

def get_metrics(df):
    results_df = df.copy()

    results_df["Brand_Color"] = results_df["Result"].apply(lambda x: str(x[0]) + "-" + str(x[1]))

    pred_df = results_df[["Brand_Color"]] #For running example we don't need brand  

    pred_list = pred_df.astype(str).values.tolist() #convert DF to list of strings, easier for needed logic

    ground_truth_df = results_df.copy()

    ground_truth_df["Brand_Color"] = ground_truth_df["Ground Truth"].apply(lambda x : get_max(x))

    ground_truth_df = ground_truth_df[["Brand_Color"]] #For running example we don't need brand


    ground_truth_list = ground_truth_df.astype(str).values.tolist() #convert DF to list of strings, easier for needed logic

    correct = 0
    total = 0


    for i in range(len(ground_truth_list)):
        if ground_truth_list[i] == pred_list[i]:
            correct +=1
        
        total += 1

    ACC = correct/total 

    return 0,0,0,0,ACC,0,0,0