import numpy as np

def get_metrics(df):
    results_df = df.copy()

    results = results_df["Result"].values
    gts = results_df["Ground Truth"].values

    err = results_df["Error"].values

    TP = 0
    TN = 0
    FP = 0
    FN = 0

    for i in range(len(results)):
        r = results[i]
        gt = gts[i]

        if err[i] in ["True", "true", True]:
            continue

        if r == 1 and gt == 1:
            TP += 1
        elif r == 1 and gt == 0:
            FP += 1
        elif r == 0 and gt == 1:
            FN += 1
        if r == 0 and gt == 0:
            TN += 1

    ACC = (TP + TN) / (TP + TN + FP + FN)

    return 0,0,0,0,ACC,0,0,0
