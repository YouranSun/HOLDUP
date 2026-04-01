import pandas as pd
import numpy as np
from prompt.aggregate_group_name_prompt import aggregate_group_name_formatter

def aggregate_group_names_lotus(labels: list[str], n_clusters: int, hint: str):
    df_labels = pd.DataFrame(labels, columns=["labels"])
    clustered = df_labels.sem_index("labels", "labels_index").sem_cluster_by("labels", n_clusters)
    clustered = clustered.sem_agg(
        f"You're performing a clustering task: {hint}. "
        "Summarize the labels in {labels} into one phrase and output this phrase."
        "Output concisely with the phrase and nothing else."
        ,
        group_by=["cluster_id"]
    )
    return clustered["_output"].tolist()

def aggregate_group_names(df: pd.DataFrame, labels: list[int], n_clusters: int, cluster_col: str, hint: str, model):
    messages = []

    labels_np = np.asarray(labels)

    for c in range(n_clusters):
        mask = (labels_np == c)
        datapoints = df.loc[mask, cluster_col].tolist()
        message = aggregate_group_name_formatter(datapoints, hint)
        messages.append(message)
    
    lm_output = model(messages)

    return lm_output.outputs