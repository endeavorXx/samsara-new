import numpy as np

def get_metrics(df):
    results_df = df.copy()

    results = results_df["Result"].values
    gts = results_df["Ground Truth"].values

    frames = results_df["Processed Frames"].values

    ACCS = []

    for i in range(len(results)):
        r = results[i]
        gt = gts[i]

        f = frames[i]

        TP, TN, FP, FN = 0, 0, 0, 0

        if r > gt:
            TP = gt
            FP = r - gt
            TN = (f*12) - r
        else:
            TP = r
            FN = gt - r
            TN = (f*12) - gt

        ACC = (TP + TN) / (TP + TN + FN + FP)
        ACCS.append(ACC)

    ACC = np.mean(ACCS)

    return 0,0,0,0,ACC,0,0,0
