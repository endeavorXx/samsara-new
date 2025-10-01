import numpy as np

def get_metrics(df):
    results_df = df.copy()

    results = results_df["Result"].apply(lambda x : [y[0] for y in x]).values
    gts = results_df["Ground Truth"].apply(lambda x : [y[0] for y in x]).values

    ACCS = []

    for i in range(len(results)):
        ACC = sum([1/3 if r in gts[i] else 0 for r in results[i]])

        ACCS.append(ACC)

    ACC = np.mean(ACC)

    return 0,0,0,0,ACC,0,0,0
