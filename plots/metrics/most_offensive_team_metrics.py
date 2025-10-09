import numpy as np

def get_metrics(df):
    results_df = df.copy()

    results = results_df["Result"].values
    gts = results_df["Ground Truth"].values

    ACCS = []

    for i in range(len(results)):
        r = results[i]
        gt = gts[i]

        ACCS.append(r == gt)

    ACC = np.mean(ACCS)

    return 0,0,0,0,ACC,0,0,0
