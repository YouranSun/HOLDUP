import pandas as pd
import numpy as np

import lotus
from prompt.lotus_prompt import label_group_names_with_hint_lotus_formatter

def label_group_names_with_hint_lotus(df: pd.DataFrame, cluster_col: str, hint: str):
    prompt = label_group_names_with_hint_lotus_formatter(cluster_col=cluster_col, hint=hint)
    df_mapped = df.sem_map(prompt)

    return df_mapped["_map"].tolist()

def label_group_names_with_hint_lotus(df: pd.DataFrame, model: lotus.models.LM, **cfg):
    cluster_col = cfg["cluster_col"]
    hint = cfg["hint"]
    prompt = label_group_names_with_hint_lotus_formatter(cluster_col=cluster_col, hint=hint)
    df_mapped = df.sem_map(prompt)

    return df_mapped["_map"].tolist()