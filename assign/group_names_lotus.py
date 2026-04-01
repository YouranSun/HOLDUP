import pandas as pd

from prompt.lotus_prompt import assign_group_names_lotus_formatter

def assign_group_names_lotus(df: pd.DataFrame, group_names: list[str], cluster_col: str, n_clusters: int, hint: str):
    if 'group_names' in df.columns:
        df = df.drop('group_names', axis=1)
    prompt = assign_group_names_lotus_formatter(group_names=group_names, cluster_col=cluster_col, n_clusters=n_clusters, hint=hint)

    assignment = df.sem_map(prompt)["_map"]
    cluster_id, _ = pd.factorize(assignment)
    return cluster_id