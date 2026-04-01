import pandas as pd
import numpy as np
import random

# import lotus
from lotus.models import LM
from lotus.templates import task_instructions
from lotus.types import (
    LMOutput,
)


def lm_pairwise_advice_postprocess(lm_answers):
    def process_outputs(answer):
        if "Yes" in answer:
            return 1
        elif "No" in answer:
            return 0
        else:
            return -1
    outputs = [process_outputs(answer) for answer in lm_answers]
    return outputs

def get_pairwise_lm_advice(
        df: pd.DataFrame,
        model: LM,
        col_name: str,
        ncentroids: int,
        user_instruction: str):
    inputs = []
    for i in range(0, len(df)):
        for j in range(0, i):
            print(i, j)
            prompt = task_instructions.clustering_pair_formatter(
                model,
                col_name,
                ncentroids,
                len(df),
                user_instruction,
                df.iloc[i][col_name],
                df.iloc[j][col_name],
            )
            inputs.append(prompt)

    lm_output: LMOutput = model(
        inputs, show_progress_bar=True, progress_bar_desc = "Pairwise advice"
    )

    print(lm_output)

    postprocess_output = lm_pairwise_advice_postprocess(lm_output.outputs)

    ml = []
    cl = []
    index = 0
    for i in range(0, len(df)):
        for j in range(0, i):
            if postprocess_output[index] == 1:
                ml.append((i, j))
            elif postprocess_output[index] == 0:
                cl.append((i, j))
            index += 1
    return ml, cl

def get_labels_by_lm(
        df: pd.DataFrame,
        model: LM,
        col_name,
        sample_indices,
        cluster_ids_sample,
        ncentroids,
        user_instruction,
):
    text_groups = [[] for _ in range(ncentroids)]
    for i in range(0, len(sample_indices)):
        cluster_id = cluster_ids_sample[i][0]
        text_groups[cluster_id].append(df.iloc[sample_indices[i]][col_name])

    label_set = []
    inputs = []
    for i in range(0, ncentroids):
        prompt = [
            {
                "role": "system",
                "content": (
                    "You are an expert in clustering and text categorization. "
                    "You are given a group of texts that have been clustered together. "
                    f"The clustering task is: {user_instruction}",
                    "Your task is to summarize a category label that best describes the shared topic or theme among them. "
                    "The category should be concise and typical. "
                    # "Answer in a few words."
                    "Answer in one word."
                ),
            },
            {
                "role": "user",
                "content": f"""News Texts:
        {text_groups[i]}"""
            }
        ]
        inputs.append(prompt)

    lm_output: LMOutput = model(
        inputs, show_progress_bar=True, progress_bar_desc="Summarizing Labels"
    )
    print(lm_output)
    label_set = []
    for answer in lm_output.outputs:
        if answer != "[ERROR]":
            label_set.append(answer)

    inputs = []
    for _, row in df.iterrows():  # 注意 df 是 DataFrame，不是 list
        text = row[col_name]

        # 构造 prompt，把 label_set 嵌入进去
        label_options = "\n".join(f"- {label}" for label in label_set)

        prompt = [
            {
                "role": "system",
                "content": (
                    "You are a text classification assistant. "
                    "Your task is to assign a short, meaningful label to a given text. "
                    "You will be provided with a list of existing labels. "
                    "If one of them fits the text well, choose it. "
                    "Otherwise, generate a new label that is logically consistent and stylistically similar to the existing labels. "
                    "Answer in a few words only."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"You are assigning a short label to the following text:\n"
                    f"\"{text}\"\n\n"
                    f"The existing label set is:\n"
                    f"{label_options}\n\n"
                    f"If one of the existing labels fits well, choose it. "
                    f"If none of them fits, generate a new label that is logically consistent and stylistically similar to the existing labels.\n"
                    f"Answer in a few words only."
                ),
            },
        ]

        inputs.append(prompt)

    lm_output: LMOutput = model(
        inputs, show_progress_bar=True, progress_bar_desc="Assigning Labels"
    )

    labels = lm_output.outputs

    ml = []
    cl = []
    for i in range(0, len(df)):
        if labels[i] != "[ERROR]":
            for j in range(0, i):
                if labels[i] == labels[j]:
                    ml.append((i, j))
    return ml, cl

def get_clustering_assignment_20_batch_groundtruth(
    samples: list[pd.DataFrame],
    true_label_col: str,
):
    results = []
    for sample_20 in samples:
        clusters = sample_20[true_label_col].to_list()
        results.append(clusters)
    return results


def get_cluster_names_lists(
    samples: list[pd.DataFrame],
    cluster_col: str,
    n_clusters: int,
    hint: str,
    model: LM,
    is_batched: bool = True
):
    messages = []
    name_lists = []
    for i in range(0, len(samples)):
        message = task_instructions.find_cluster_name_formatter(samples[i], cluster_col, n_clusters, hint)
        if is_batched:
            messages.append(message)
        else:
            lm_output = model([message], show_progress_bar=False)
            try:
                name_list = safe_json_loads(lm_output.outputs[0])
            except Exception as e:
                print(f"[cluster-trial] parse error: {e} | raw={lm_output.outputs[0]}")
                name_list = None
            name_lists.append(name_list)
    if is_batched:
        lm_output = model(messages, show_progress_bar=True)
        for i in range(0, len(samples)):
            try:
                name_list = safe_json_loads(lm_output.outputs[i])
            except Exception as e:
                print(f"[cluster-trial] parse error: {e} | raw={lm_output.outputs[i]}")
                name_list = None
            name_lists.append(name_list)
    return name_lists

def assign_clusters_by_datapoints(
    df: pd.DataFrame,
    sample: pd.DataFrame,
    labels_sample: list[int],
    cluster_col: str,
    hint: str,
    n_clusters: int,
    model,
    is_batch: bool = True # TODO: False
):
    sample_contents = sample[cluster_col].to_list()
    messages = []
    for item in df[cluster_col]:
        message = task_instructions.predict_label_formatter(sample_contents, labels_sample, item, n_clusters, hint)
        messages.append(message)

    lm_output = model(messages, show_progress_bar=True)
    clusters=[]
    for i in range(0, len(df)):
        try:
            id = safe_json_loads(lm_output.outputs[i])
        except Exception as e:
            print(f"[cluster-trial] parse error: {e} | raw={lm_output.outputs[0]}")
            id = 0      
        id = max(0, min(id, n_clusters - 1))
        clusters.append(id)
    return clusters

def summarize_cluster_names(df, labels, cluster_col: str, hint: str, model) -> str:
    messages = []
    names_list = []
    
    for cluster_id in sorted(set(labels)):
        # 拿出这个 cluster 的文本样本
        cluster_samples = df[[lab == cluster_id for lab in labels]]
        message = task_instructions.summarize_cluster_name_formatter(cluster_samples, cluster_col, hint)
        messages.append(message)
    
    lm_output = model(messages, show_progress_bar=False)

    for i, cluster_id in enumerate(sorted(set(labels))):
        cluster_name = lm_output.outputs[i]
        # names_list.append((cluster_id, cluster_name))
        names_list.append(cluster_name)
    
    return names_list

def summarize_cluster_names_full(
    df: pd.DataFrame,
    labels: list[int],
    cluster_col: str,
    hint: str,
    model,
    max_examples_per_cluster: int = 5,
    show_progress_bar: bool = True
) -> list[str]:
    """
    Summarize names for each cluster using an LLM, with global context for better distinctiveness.
    """
    cluster_ids = sorted(set(labels))

    # 全局抽样：每个 cluster 取代表样本
    all_clusters_samples = [
        df[np.array(labels) == cid][cluster_col].tolist()
        for cid in cluster_ids
    ]

    # 为每个 cluster 生成 prompt
    messages = []
    for cid in cluster_ids:
        current_cluster_df = df[np.array(labels) == cid]
        message = task_instructions.summarize_cluster_name_formatter_full(
            current_cluster_df=current_cluster_df,
            all_clusters_samples=all_clusters_samples,
            cluster_col=cluster_col,
            hint=hint,
            current_cluster_id=cid,
        )
        messages.append(message)

    # 批量调用 LLM
    lm_output = model(messages, show_progress_bar=show_progress_bar, progress_bar_desc="Summarizing cluster names")

    # 提取输出
    cluster_names = [out.strip() for out in lm_output.outputs]
    return cluster_names