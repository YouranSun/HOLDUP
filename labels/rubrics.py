import pandas as pd
from lotus.models import LM

from prompt.rubrics_prompt import classification_rubrics_formatter

def classification_rubrics(df: pd.DataFrame, model: LM, **cfg):
    cluster_col = cfg["cluster_col"]
    n_clusters = cfg["n_clusters"]
    group_names = cfg["gt_names"]
    hint = cfg["hint"]
    message = classification_rubrics_formatter(df.sample(50), cluster_col=cluster_col, group_names=group_names, hint=hint, n_clusters=n_clusters)
    lm_output = model([message])
    rubrics = lm_output.outputs[0]
    rubrics += "Avoid always giving scores in the middle range. Try to also give the higheset score when possible."
    return rubrics