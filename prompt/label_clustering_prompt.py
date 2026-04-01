import pandas as pd

def label_clustering_formatter(
    df: pd.DataFrame,
    n_clusters: int,
    cluster_col: str,
    hint: str,
):
    n = len(df)
    items = df[cluster_col].tolist()

    sys_instruction = (
        f"You are an expert in semantic clustering. Your task is to group {n} texts into {n_clusters} coherent categories. "
        f"The clustering goal is: {hint}.\n"
        "Output a JSON list of cluster assignments. For each input text, assign a cluster ID from 0 to "
        f"{n_clusters - 1}. Your clustering must have exactly {n_clusters} clusters. Only output the JSON list of cluster indices.\n\n"
        "Guidelines:\n"
        "- Items that should be assigned to the same clusters under the goal share the same cluster ID.\n"
        "- The size of the clusters might not be balanced.\n"
        f"- Each number you output must be between 0 and {n_clusters - 1}.\n"
    )

    user_instruction = "Texts to cluster:\n" + "\n".join(
        [f"{i}. {item}" for i, item in enumerate(items)]
    )

    messages = [
        {"role": "system", "content": sys_instruction},
        {"role": "user", "content": user_instruction},
    ]
    return messages

# def label_similar_pairs_formatter(
#     df: pd.DataFrame,
#     cluster_col: str,
#     hint: str,
#     gt_names: list[str] = None,
# ):
#     items = df[cluster_col].tolist()

#     user_instruction = "Texts to cluster:\n" + "\n".join(
#         [f"{i}. {item}" for i, item in enumerate(items)]
#     )

#     gt_instruction = ""
#     if gt_names is not None:
#         gt_str = "\n".join([f"- {name}" for name in gt_names])
#         gt_instruction = (
#             "\n\n"
#             "Possible clusters:\n"
#             f"{gt_str}\n"
#             "Only consider the pairs in the same clusters list above."
#         )

#     sys_instruction = (
#         "You are an expert in semantic clustering. "
#         "Below are several samples (each with an ID). "
#         "Your task is to suggest a list of pairs of samples that are **most likely to belong to the same cluster**, "
#         "based on their semantic similarity and the given hint. "
#         "The number of pairs can be arbitrary, as long as you think they should belong to the same cluster.\n"
#         "For each pairs you should get the cluster name in the give name list that the two samples belong to. But don't output this name.\n"
#         f"Hint: {hint}"
#         f"{gt_instruction}\n\n"
#         "Please output ONLY a JSON list of pairs of IDs (no extra text), for example:\n"
#         "[[0, 1], [2, 5], [6, 7]]"
#     )

#     return [
#         {"role": "system", "content": sys_instruction},
#         {"role": "user", "content": user_instruction},
#     ]

def label_similar_pairs_formatter(df: pd.DataFrame, cluster_col: str, hint: str, n_pairs: int = None):
    items = df[cluster_col].tolist()
    items_str = '\n'.join([f'{i}. {item}' for i, item in enumerate(items)])
    user_instruction = (
        "Below are several samples (each with an ID). "
        # f"Your task is to suggest exactly {n_pairs} pairs of samples that are **most likely to belong to the same cluster**,"
        f"Your task is to suggest a list of pairs of samples that are **most likely to belong to the same cluster**,"
        "based on their semantic similarity and the given hint."
        "The number of pairs can be arbitrary, as long as you think they should belong to the same cluster."
        # "You need to give all possible pairs. Don't be conservative."
        "\n"
        f"Hint: {hint}"
        "Please output ONLY a JSON list of pairs of IDs (no extra text), for example:"
        "[[0, 5], [2, 4], [3, 1]]"
        "Texts to cluster:\n"
        f"{items_str}"
    )

    sys_instruction = (
        "You are an expert in semantic clustering."
    )
    

    return [
        {"role": "system", "content": sys_instruction},
        {"role": "user", "content": user_instruction}
    ]

def label_pair_formatter(
    text_a: str,
    text_b: str,
    hint: str,
):
    sys_instruction = (
        "You are an expert in semantic clustering. Your task is to determine whether two texts "
        "should belong to the same semantic cluster.\n"
        f"The clustering goal is: {hint}.\n\n"
        "Output a single number:\n"
        "- 1 if the two texts should be in the same cluster.\n"
        "- 0 if they should be in different clusters.\n\n"
        "Only output 0 or 1. Do not output anything else."
    )

    user_instruction = (
        "Text A:\n"
        f"{text_a}\n\n"
        "Text B:\n"
        f"{text_b}\n\n"
        "Do these two texts belong to the same cluster?"
    )

    messages = [
        {"role": "system", "content": sys_instruction},
        {"role": "user", "content": user_instruction},
    ]

    return messages