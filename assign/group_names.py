import pandas as pd
import numpy as np
import math
import os
import random
import string
from utils.utils import safe_json_loads, cosine_sim, hungarian
from prompt.assign_group_names_prompt import (
    assign_group_names_topk_formatter,
    assign_group_names_batch_formatter,
    assign_group_names_topk_few_shot_formatter,
    assign_group_names_formatter,
    assign_group_names_cluster_formatter,
    assign_group_names_topk_cluster_formatter
)
from prompt.scoring_prompt import assign_scores_cluster_formatter
from lotus.settings import settings
from lotus.vector_store.faiss_vs_update import FaissVSUpdate
from lotus.models.openai_rm import AzureOpenAIEmbeddingRM
from lotus.models.sentence_transformers_rm import SentenceTransformersRM
from collections import defaultdict, Counter

def assign_group_names_topk(
    df: pd.DataFrame,
    cluster_col: str,
    hint: str,
    group_names: list[str],
    model,
    rubrics: str=None,
    top_k: int = 2,
):
    labels = []
    top_k = min(top_k, len(group_names))

    messages = []
    for _, row in df.iterrows():
        datapoint = row[cluster_col]
        message =  assign_group_names_topk_formatter(group_names, hint, datapoint, rubrics=rubrics, k=top_k)
        messages.append(message)

    lm_output = model(messages, show_progress_bar=True)

    for i, row in enumerate(df.itertuples()):
        raw_output = lm_output.outputs[i]
        # print(raw_output)
        try:
            topk_labels = safe_json_loads(raw_output)
            if not isinstance(topk_labels, list):
                raise ValueError("Expected a list of cluster labels")
        except Exception as e:
            print(f"[assign_clusters_by_names_topk] parse error: {e}, raw={raw_output}")
            topk_labels = [0]
        
        best_label = topk_labels[0] if topk_labels else 0
        if best_label < 0 or best_label >= len(group_names):
            best_label = -1
        labels.append(best_label)

    return labels

def assign_group_names(
    df: pd.DataFrame,
    cluster_col: str,
    hint: str,
    group_names: list[str],
    model,
    rubrics: str=None,
):
    labels = []

    messages = []
    for _, row in df.iterrows():
        datapoint = row[cluster_col]
        message =  assign_group_names_formatter(group_names, hint, datapoint, rubrics=rubrics)
        messages.append(message)

    lm_output = model(messages, show_progress_bar=True)

    for i, row in enumerate(df.itertuples()):
        raw_output = lm_output.outputs[i]
        # print(raw_output)
        try:
            best_label = int(raw_output)
        except Exception as e:
            print(f"[assign_clusters_by_names_topk] parse error: {e}, raw={raw_output}")
            best_label = -1
        
        if best_label < 0 or best_label >= len(group_names):
            best_label = -1
        labels.append(best_label)

    return labels

def assign_group_names_with_samples(
    df: pd.DataFrame,
    cluster_col: str,
    hint: str,
    group_names: list[str],
    model,
    sample_size: int = 20,
    num_trials: int = 5,
):
    all_messages = []
    row_indices = []

    for row_idx, row in enumerate(df.itertuples()):
        datapoint = getattr(row, cluster_col)

        for _ in range(num_trials):
            samples = df.sample(n=sample_size)[cluster_col].tolist()
            message = assign_group_names_formatter(
                group_names, hint, datapoint, rubrics=None, samples=samples
            )
            all_messages.append(message)
            row_indices.append(row_idx)

    lm_output = model(all_messages, show_progress_bar=True)

    row_preds = [[] for _ in range(len(df))]

    for i, raw_output in enumerate(lm_output.outputs):
        row_idx = row_indices[i]

        try:
            pred = int(raw_output)
        except Exception as e:
            print(f"[parse error] {e}, raw={raw_output}")
            pred = -1

        if pred < 0 or pred >= len(group_names):
            pred = -1

        row_preds[row_idx].append(pred)

    final_labels = []
    for preds in row_preds:
        print(preds)
        if not preds:
            final_labels.append(-1)
            continue

        counter = Counter(preds)
        if len(counter) > 1 and -1 in counter:
            del counter[-1]

        if not counter:
            final_labels.append(-1)
        else:
            final_labels.append(counter.most_common(1)[0][0])

    return final_labels


def assign_group_names_batch(
    df: pd.DataFrame,
    cluster_col: str,
    hint: str,
    group_names: list[str],
    batch_size: int,
    rng,
    model,
):
    shuffled_idx = rng.permutation(df.index.to_numpy())
    df_shuffled = df.loc[shuffled_idx]

    labels_dict = {}
    messages = []
    batches = []

    for start in range(0, len(df_shuffled), batch_size):
        batch_df = df_shuffled.iloc[start:start + batch_size]

        datapoints = batch_df[cluster_col].tolist()
        message =  assign_group_names_batch_formatter(group_names, hint, datapoints)
        
        batches.append(batch_df)
        messages.append(message)

    lm_output = model(messages, show_progress_bar=True)

    for batch_df, raw_output in zip(batches, lm_output.outputs):
        print(raw_output)
        try:
            batch_labels = safe_json_loads(raw_output)
            if not isinstance(batch_labels, list) or len(batch_labels) != len(batch_df):
                raise ValueError("Expected a list of cluster labels")
        except Exception as e:
            print(f"[assign_clusters_by_names_topk] parse error: {e}, raw={raw_output}")
            batch_labels = [-1] * len(batch_df)

        for idx, label in zip(batch_df.index, batch_labels):
            labels_dict[idx] = label

    labels = [labels_dict[idx] for idx in df.index]

    return labels

def assign_group_names_topk_few_shot(
    df: pd.DataFrame,
    cluster_col: str,
    hint: str,
    group_names: list[str],
    sample: pd.DataFrame,
    labels_sample: list[str],
    model,
    top_k: int = 2,
):
    labels = []
    top_k = min(top_k, len(group_names))

    messages = []
    for _, row in df.iterrows():
        datapoint = row[cluster_col]
        message = assign_group_names_topk_few_shot_formatter(group_names, hint, datapoint, sample[cluster_col].tolist(), labels_sample, k=top_k)
        messages.append(message)

    lm_output = model(messages, show_progress_bar=True)

    for i, row in enumerate(df.itertuples()):
        raw_output = lm_output.outputs[i]
        print(raw_output)
        try:
            topk_labels = safe_json_loads(raw_output)
            if not isinstance(topk_labels, list):
                raise ValueError("Expected a list of cluster labels")
        except Exception as e:
            print(f"[assign_clusters_by_names_topk] parse error: {e}, raw={raw_output}")
            topk_labels = [0]
        
        best_label = topk_labels[0] if topk_labels else 0
        if best_label < 0 or best_label >= len(group_names):
            best_label = -1
        labels.append(best_label)

    return labels

# With log prob

def assign_group_names_bipartite_matching(
    df: pd.DataFrame,
    cluster_col: str,
    hint: str,
    group_names: list[str],
    labels: list[int],
    model,
    top_k: int = 5,
    true_label_col: str = "cluster_id"
):
    n_clusters = len(group_names)
    top_k = min(top_k, len(group_names))

    labels_np = np.asarray(labels)
    labels_out = np.asarray([-1] * len(df))

    messages = []
    cluster_datapoints = []

    for c in range(n_clusters):
        mask = (labels_np == c)
        datapoints = df.loc[mask, cluster_col].tolist()
        cluster_datapoints.append(datapoints)

        message = assign_group_names_cluster_formatter(group_names, hint, datapoints)
        
        messages.append(message)
    
    # print(model.model)
    lm_output = model(messages, logprobs=True)
    
    W = np.zeros((n_clusters, n_clusters))
    for c in range(n_clusters):
        # print(f"Cluster {c}")
        mask = (labels_np == c)
        truths = df.loc[mask, true_label_col].tolist()
        # print(truths)
        probs = {k: 0.0 for k in (-1, *range(n_clusters))}
        if lm_output.logprobs[c] is not None and lm_output.logprobs[c][0] is not None:
            for item in lm_output.logprobs[c][0].top_logprobs:
                try:
                    s = str(item.token).strip()

                    if s == "_":
                        value = -1
                    elif len(s) == 1 and s in (string.ascii_lowercase + string.ascii_uppercase):
                        symbols = string.ascii_lowercase + string.ascii_uppercase
                        value = symbols.index(s)
                    else:
                        value = -1

                    if not (value >= -1 and value < n_clusters):
                        value = -1

                except Exception as e:
                    print(f"Failed to parse class label from LLM output: [{item.token}] [{s}]")
                    s = None
                    value = -1

                # print(s, value, item.logprob, None if value == -1 else group_names[value])
                if s is not None:
                    probs[value] += math.exp(item.logprob)
        probs[-1] = 0
        # print(probs)
        total = sum(probs.values())

        if total > 0:
            for k in probs:
                # print(k, probs[k], probs[k] / total)
                probs[k] /= total

        W[c] = np.array([probs[j] for j in range(n_clusters)]) * len(cluster_datapoints[c])

    matching = hungarian(W)

    for c in range(n_clusters):
        mask = (labels_np == c)
        labels_out[mask] = matching[c]

    return labels_out.tolist()

def assign_group_names_cluster_majority(
    df: pd.DataFrame,
    cluster_col: str,
    hint: str,
    group_names: list[str],
    labels: list[int],
    model,
    top_k: int = 5,
    true_label_col: str = "cluster_id"
):
    n_clusters = len(group_names)
    top_k = min(top_k, len(group_names))

    labels_np = np.asarray(labels)
    labels_out = np.asarray([-1] * len(df))

    messages = []
    cluster_datapoints = []

    message_indices = [[] for c in range(n_clusters)]

    for c in range(n_clusters):
        mask = (labels_np == c)
        datapoints = df.loc[mask, cluster_col].tolist()
        cluster_datapoints.append(datapoints)

        for row in datapoints:
            sample = [row]
            
            message_indices[c].append(len(messages))
            message = assign_group_names_topk_cluster_formatter(group_names, hint, sample, k=top_k,)
            messages.append(message)
    
    lm_output = model(messages)

    topk_labels_all = []
    for c in range(n_clusters):
        bucket = []
        for idx in message_indices[c]:
            raw_output = lm_output.outputs[idx]
            try:
                topk_labels = safe_json_loads(raw_output)
                if not isinstance(topk_labels, list) or len(topk_labels) == 0:
                    raise ValueError("Expected a list of cluster labels")
            except Exception as e:
                print(f"[assign_clusters_by_names_topk] parse error: {e}, raw={raw_output}")
                topk_labels = [-1]    

            bucket.append(topk_labels[0])
        topk_labels_all.append(Counter(bucket))

    matching = {}

    for c in range(n_clusters):
        counters = topk_labels_all[c]

        if len(counters) == 0:
            assigned_label = -1
        else:
            assigned_label = counters.most_common(1)[0][0]

        matching[c] = assigned_label

        mask = (labels_np == c)
        labels_out[mask] = assigned_label

    print(labels_np)
    print(labels_out)
    print(matching)

    return labels_out.tolist()

def assign_group_names_topk_cluster(
    df: pd.DataFrame,
    cluster_col: str,
    hint: str,
    group_names: list[str],
    labels: list[int],
    model,
    top_k: int = 5,
    true_label_col: str = "cluster_id"
):
    n_clusters = len(group_names)
    top_k = min(top_k, len(group_names))

    labels_np = np.asarray(labels)
    labels_out = np.asarray([-1] * len(df))

    messages = []
    cluster_datapoints = []

    n_samples = 20

    message_indices = [[] for c in range(n_clusters)]

    for c in range(n_clusters):
        mask = (labels_np == c)
        datapoints = df.loc[mask, cluster_col].tolist()
        cluster_datapoints.append(datapoints)

        message_indices[c].append(len(messages))
        message = assign_group_names_topk_cluster_formatter(group_names, hint, datapoints, k=top_k,)
        messages.append(message)
    
    lm_output = model(messages)

    topk_labels_all = []
    for c in range(n_clusters):
        bucket = []
        for idx in message_indices[c]:
            raw_output = lm_output.outputs[idx]
            try:
                topk_labels = safe_json_loads(raw_output)
                if not isinstance(topk_labels, list) or len(topk_labels) == 0:
                    raise ValueError("Expected a list of cluster labels")
            except Exception as e:
                print(f"[assign_clusters_by_names_topk] parse error: {e}, raw={raw_output}")
                topk_labels = [-1]    

            bucket.append(topk_labels[0])
        topk_labels_all.append(Counter(bucket))

    matching = {}

    for c in range(n_clusters):
        counters = topk_labels_all[c]

        if len(counters) == 0:
            assigned_label = -1
        else:
            assigned_label = counters.most_common(1)[0][0]

        matching[c] = assigned_label

        mask = (labels_np == c)
        labels_out[mask] = assigned_label

    print(labels_np)
    print(labels_out)
    print(matching)

    return labels_out.tolist()

def assign_group_names_cluster_with_samples(
    df: pd.DataFrame,
    cluster_col: str,
    hint: str,
    group_names: list[str],
    labels: list[int],
    model,
    top_k: int = 5,
    true_label_col: str = "cluster_id",
    neg_samples_per_cluster: int = 10,
):
    n_clusters = len(group_names)
    top_k = min(top_k, len(group_names))

    labels_np = np.asarray(labels)
    labels_out = np.asarray([-1] * len(df))

    messages = []
    cluster_datapoints = []

    # 先把每个 cluster 的 datapoints cache 下来
    for c in range(n_clusters):
        mask = (labels_np == c)
        datapoints = df.loc[mask, cluster_col].tolist()
        cluster_datapoints.append(datapoints)

    message_indices = [[] for _ in range(n_clusters)]

    for c in range(n_clusters):
        pos_samples = cluster_datapoints[c]

        # -------- negative samples --------
        neg_pool = []
        for c2 in range(n_clusters):
            if c2 == c:
                continue
            neg_pool.extend(cluster_datapoints[c2])

        if len(neg_pool) > 0:
            neg_samples = random.sample(
                neg_pool,
                k=min(len(neg_pool), neg_samples_per_cluster)
            )
        else:
            neg_samples = []

        # -------- 构造 message --------
        message_indices[c].append(len(messages))

        message = assign_group_names_topk_cluster_formatter(
            group_names,
            hint,
            pos_samples,
            k=top_k,
            negatives=neg_samples,   # 关键区别在这里
        )
        messages.append(message)

    lm_output = model(messages)

    # -------- aggregation --------
    topk_labels_all = []
    for c in range(n_clusters):
        bucket = []
        for idx in message_indices[c]:
            raw_output = lm_output.outputs[idx]
            try:
                topk_labels = safe_json_loads(raw_output)
                if not isinstance(topk_labels, list) or len(topk_labels) == 0:
                    raise ValueError("Expected a list of cluster labels")
            except Exception as e:
                print(f"[assign_clusters_by_names_topk] parse error: {e}, raw={raw_output}")
                topk_labels = [-1]

            bucket.append(topk_labels[0])

        topk_labels_all.append(Counter(bucket))

    matching = {}

    for c in range(n_clusters):
        counters = topk_labels_all[c]

        if len(counters) == 0:
            assigned_label = -1
        else:
            assigned_label = counters.most_common(1)[0][0]

        matching[c] = assigned_label

        mask = (labels_np == c)
        labels_out[mask] = assigned_label

    print(labels_np)
    print(labels_out)
    print(matching)

    return labels_out.tolist()