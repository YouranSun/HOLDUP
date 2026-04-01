import pandas as pd

def write_wrong_pairs(df: pd.DataFrame, true_label_col: str, labels: list[int]):
    with open("output/wrong_pairs.txt", "w") as f:
        for i in range(0, len(df)):
            for j in range(i + 1, len(df)):
                if (df.iloc[i][true_label_col] == df.iloc[j][true_label_col]) != (labels[i] == labels[j]):
                    print(i, j, file=f)