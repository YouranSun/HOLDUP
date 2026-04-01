import pandas as pd
from collections import defaultdict, Counter
from sklearn.metrics import pair_confusion_matrix
from sklearn.metrics import confusion_matrix
from scipy.optimize import linear_sum_assignment
import statistics

def macro_precision_recall(df, col_true='col1', col_pred='col2'):
    pred_clusters = defaultdict(set)
    gold_clusters = defaultdict(set)

    for i, row in df.iterrows():
        gold_clusters[row[col_true]].add(i)
        pred_clusters[row[col_pred]].add(i)

    num_prec = 0
    for pred in pred_clusters.values():
        if any(pred <= gold for gold in gold_clusters.values()):
            num_prec += 1
    precision = num_prec / len(pred_clusters)

    num_rec = 0
    for gold in gold_clusters.values():
        if any(gold <= pred for pred in pred_clusters.values()):
            num_rec += 1
    recall = num_rec / len(gold_clusters)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0

    return precision, recall, f1

def micro_precision_recall(df, col_true='col1', col_pred='col2'):
    pred_clusters = defaultdict(list)
    gold_clusters = defaultdict(list)

    for idx, row in df.iterrows():
        if row[col_pred] == -1:
            continue
        pred_clusters[row[col_pred]].append(idx)
        gold_clusters[row[col_true]].append(idx)

    labels_true = df[col_true]
    labels_pred = df[col_pred]
    N = len(df)

    correct_prec = 0
    for cluster in pred_clusters.values():
        gold_labels = labels_true.loc[cluster]
        majority_label = gold_labels.mode().iloc[0]
        correct_prec += (gold_labels == majority_label).sum()

    correct_rec = 0
    for cluster in gold_clusters.values():
        pred_labels = labels_pred.loc[cluster]
        majority_label = pred_labels.mode().iloc[0]
        correct_rec += (pred_labels == majority_label).sum()

    precision = correct_prec / N
    recall = correct_rec / N
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0

    return precision, recall, f1

import numpy as np
from itertools import combinations

def pairwise_precision_recall(df, col_true='col1', col_pred='col2'):
    y_true = df[col_true].values
    y_pred = df[col_pred].values
    n = len(y_true)

    total = 0
    correct = 0

    for i, j in combinations(range(n), 2):
        # true relation
        if y_true[i] > y_true[j]:
            rel_true = 1
        elif y_true[i] < y_true[j]:
            rel_true = -1
        else:
            rel_true = 0

        # pred relation
        if y_pred[i] > y_pred[j]:
            rel_pred = 1
        elif y_pred[i] < y_pred[j]:
            rel_pred = -1
        else:
            rel_pred = 0

        total += 1
        if rel_true == rel_pred:
            correct += 1

    precision = correct / total if total > 0 else 0.0
    recall = correct / total if total > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0

    return precision, recall, f1

from collections import Counter

def cluster_majority_accuracy(df, col_true='col1', col_pred='col2'):
    y_true = df[col_true].to_numpy()
    y_pred = df[col_pred].to_numpy()

    correct = (y_true == y_pred).sum()
    accuracy = correct / len(df) if len(df) > 0 else 0.0
    return accuracy

def summarize(all_metrics, key):
    vals = [m[key] for m in all_metrics]
    mean = sum(vals) / len(vals)
    var = statistics.pvariance(vals)
    std = statistics.pstdev(vals)
    return mean, var, std

import numpy as np
import pandas as pd

def evaluate_pairwise_constraints(df, true_label_col, must_link, cannot_link):
    y = df[true_label_col].to_numpy()
    n = len(y)

    # 构建全集
    must_set = set(must_link)
    cannot_set = set(cannot_link)

    y_true = []
    y_pred = []

    for i in range(n):
        for j in range(i+1, n):
            gt = int(y[i] == y[j])

            if (i, j) in must_set or (j, i) in must_set:
                pred = 1
            elif (i, j) in cannot_set or (j, i) in cannot_set:
                pred = 0
            else:
                continue

            y_true.append(gt)
            y_pred.append(pred)

    if not y_true:
        return 0, 0, 0, 0

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    acc = (y_true == y_pred).mean()
    precision = ( (y_true & y_pred).sum() ) / (y_pred.sum() + 1e-9)
    recall = ( (y_true & y_pred).sum() ) / (y_true.sum() + 1e-9)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)

    return precision, recall, f1, acc

def eval_by_LM_datapoints(df: pd.DataFrame, col_name: str, labels: list[int], hint: str, model):
    messages = []

    for i in range(len(df)):
        cluster_id = labels[i]
        same_cluster_idx = [j for j, lab in enumerate(labels) if lab == cluster_id and j != i]
        point = df.iloc[i][col_name]
        cluster_points = df.iloc[same_cluster_idx][col_name].tolist()

        def prompt_eval():
            return [{
                "role": "user",
                "content": f"""
You are given a task: {hint}.

Here is one data point:
- Candidate: {point}

Here are other data points in the same cluster:
- {cluster_points}

Question: Is the candidate an outlier compared to its cluster peers?
Answer only with 'YES' or 'NO'.
                """
            }]

        messages.append(prompt_eval())

    lm_output = model(messages, show_progress_bar=True, progress_bar_desc="Outlier eval")

    cnt_outliers = 0
    for i in range(len(df)):
        output_text = lm_output.outputs[i].strip().upper()
        if "YES" in output_text:
            cnt_outliers += 1

    return 1 - cnt_outliers / len(df)

def eval_by_LM_clusternames(
    df: pd.DataFrame,
    col_name: str,
    labels: list[int],
    hint: str,
    model
):
    cluster_ids = sorted(set(labels))
    cluster_names = {}

    messages = []
    for cid in cluster_ids:
        points = df.loc[[i for i, l in enumerate(labels) if l == cid], col_name].tolist()
        cluster_prompt = [{
            "role": "user",
            "content": f"""
You are asked to summarize the following cluster of datapoints.
Task: {hint}.

Here are the datapoints in this cluster:
{points}

Please provide a short descriptive name or label for this cluster.
            """
        }]
        messages.append(cluster_prompt)

    cluster_outputs = model(messages, show_progress_bar=True, progress_bar_desc="Cluster naming")
    for cid, out in zip(cluster_ids, cluster_outputs.outputs):
        cluster_names[cid] = out.strip()

    print(cluster_names)

    all_cluster_names_text = "\n".join(
        [f"Cluster {cid}: {name}" for cid, name in cluster_names.items()]
    )

    messages = []
    for i in range(len(df)):
        cid = labels[i]
        point = df.iloc[i][col_name]
        cluster_name = cluster_names[cid]

        outlier_prompt = [{
            "role": "user",
            "content": f"""
Task: {hint}.

Cluster names (for context):
{all_cluster_names_text}

Candidate datapoint: {point}
This datapoint is assigned to Cluster {cid} ("{cluster_name}").

Question: Is this datapoint inconsistent with its assigned cluster (i.e., an outlier)? 
Answer only with 'YES' or 'NO'.
            """
        }]
        messages.append(outlier_prompt)

    outlier_outputs = model(messages, show_progress_bar=True, progress_bar_desc="Outlier check")

    cnt_outliers = 0
    outlier_flags = []
    for out in outlier_outputs.outputs:
        text = out.strip().upper()
        if "YES" in text:
            cnt_outliers += 1
            outlier_flags.append(1)
        else:
            outlier_flags.append(0)

    return 1 - cnt_outliers / len(df)