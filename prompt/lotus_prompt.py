def label_group_names_with_hint_lotus_formatter(cluster_col: str, hint: str):
    prompt = (
        f"You're performing a clustering task: {hint} on column {{{cluster_col}}}.\n"
        "Output exactly one short label string for each input tuple. "
        "Do not output extra text or explanations."
    )
    return prompt

def agg_group_names_formatter(hint: str):
    prompt=(
        f"You're performing a clustering task: {hint}. "
        "Summarize the labels in {labels} into one phrase and output this phrase."
        "Output concisely with the phrase and nothing else."
    )
    return prompt

def assign_group_names_lotus_formatter(group_names: list[str], cluster_col: str, n_clusters: int, hint: str):
    names_str = "\n\n\n".join([f"Cluster {i}:\n {g}" for i, g in enumerate(group_names)])
    prompt = (
        f"You are an expert in semantic text clustering on the column {{{cluster_col}}}.\n"
        f"Goal: {hint}\n RULES:\n"
        f"Given an item, output the most related cluster indices.\n\n"
        f"Answer concisely with the index of the label, which is an interger from 0 to {n_clusters - 1}, without any leading words or extra characters."
        "Clusters:\n"
        f"{names_str}\n\n"
    )
    return prompt