import numpy as np

def get_plates(v):
    res = {}
    
    for dic in v: 
        plate = dic["plate"].strip().replace(",", "")
        if plate in res:
            res[plate] += 1

        else:
            res[plate] = 1


    res = [k for k, v in res.items() if v >= 2 and k != ""] #keep only keys with count bigger than 2 (repeating plates)

    return res

def get_metrics(df):
    results_df = df.copy()

    results_df["Plates"] = results_df["Result"].apply(lambda x : [y for y in x if y != ""])

    ground_truth_df = results_df.copy()

    ground_truth_df["Plates"] = ground_truth_df["Ground Truth"].apply(lambda x : np.unique([y["plate"].strip().replace(",", "") for y in x if y["plate"].strip().replace(",", "") != ""]))

    ground_truth_df = ground_truth_df[["Plates"]] #For running example we don't need brand

    ACCS = []

    for i in range(len(ground_truth_df["Plates"].values)):
        correct = 0

        pred_plates = results_df["Plates"].values[i] 
        gt_plates = ground_truth_df["Plates"].values[i]

        if len(pred_plates) == len(gt_plates) and len(pred_plates) == 0:
            ACCS.append(1)
            continue

        for plate in pred_plates:
            if plate in gt_plates:
                correct += 1
                
        
        total = len(gt_plates)

        ACCS.append(correct/total)

    ACC = np.mean(ACCS) 

    return 0,0,0,0,ACC,0,0,0