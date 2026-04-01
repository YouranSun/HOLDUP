import pandas as pd
import numpy as np
import math

from lotus.templates import task_instructions


from packages.LMCluster import get_cluster_names_lists
from packages.utils import get_multiple_samples
from evaluate import summarize


from expr.clustering_factory import register_clustering, get_clustering

from assign.group_names import (
    assign_group_names_topk,
    assign_group_names_topk_few_shot,
    assign_group_names_bipartite_matching,
    assign_group_names_batch,
    assign_group_names_topk_cluster,
    assign_group_names_cluster_majority,
    assign_group_names_cluster_with_samples
)
from labels.pairwise import get_clustering_assignment

from utils import safe_json_loads, sample_small_set

def get_consensus_names_lists(
    names_lists: list[list[str]],
    cluster_col: str,
    n_clusters: int,
    hint: str,
    model,
):
    message = task_instructions.consensus_names_list_prompt(names_lists, cluster_col, n_clusters, hint)

    lm_output = model([message], show_progress_bar=False)
    final_clusters = safe_json_loads(lm_output.outputs[0])
    return final_clusters

@register_clustering("cluster_names")
def cluster_by_names(
    df: pd.DataFrame,
    model,
    **cfg
):
    cluster_col = cfg["cluster_col"]
    n_clusters = cfg["n_clusters"]
    hint = cfg["hint"]
    rng = cfg.get("rng", np.random.default_rng(42))
    n_samples = cfg.get("n_samples", 10)
    sample_size = cfg.get("sample_size", 20)
    category_col = cfg.get("category_col", "cluster_id")

    df = df.sem_index(cluster_col, "index-by-names")
    df = df.sem_cluster_by(cluster_col, min(n_clusters, len(df)), model)
    print(df["cluster_id"].tolist())

    samples = get_multiple_samples(df=df, n_samples=n_samples, category_col=category_col, sample_size=sample_size, rng=rng)
    names_lists = get_cluster_names_lists(samples=samples, cluster_col=cluster_col, n_clusters=n_clusters, hint=hint, model=model)
    consensus_list = get_consensus_names_lists(names_lists=names_lists, cluster_col=cluster_col, n_clusters=n_clusters, hint=hint, model=model)

    print("Names lists:", names_lists)
    print("Consensus list:", consensus_list)

    labels = assign_group_names_topk(df=df, cluster_col=cluster_col, hint=hint, names_list=consensus_list, model=model)
    # print("Labels:", labels)
    return labels

@register_clustering("cluster_names_groundtruth")
def cluster_by_names_groundtruth(
    df: pd.DataFrame,
    model,
    **cfg
):
    cluster_col = cfg["cluster_col"]
    n_clusters = cfg["n_clusters"]
    hint = cfg["hint"]
    rng = cfg.get("rng", np.random.default_rng(42))
    n_samples = cfg.get("n_samples", 10)
    sample_size = cfg.get("sample_size", 20)
    category_col = cfg.get("category_col", "cluster_id")

    names_list = cfg["gt_names"]

    small_model = cfg.get("small_lm", None)

    print("Names list:", names_list)

    labels = assign_group_names_topk(df=df, cluster_col=cluster_col, hint=hint, group_names=names_list, model=small_model,)
    print("Labels:", labels)
    return labels

@register_clustering("cluster_names_groundtruth_batch")
def cluster_by_names_groundtruth_batch(
    df: pd.DataFrame,
    model,
    **cfg
):
    cluster_col = cfg["cluster_col"]
    hint = cfg["hint"]
    rng = cfg.get("rng", np.random.default_rng(42))
    batch_size = min(50, cfg["n_clusters"] * 5)
    # batch_size = 1

    names_list = cfg["gt_names"]

    print("Names list:", names_list)
    small_model = cfg.get("small_lm", None)

    labels = assign_group_names_batch(
        df=df,
        cluster_col=cluster_col,
        hint=hint,
        group_names=names_list,
        batch_size=batch_size,
        rng=rng,
        model=model,
    )

    print("Labels:", labels)
    return labels

@register_clustering("cluster_names_groundtruth_cluster")
def cluster_by_names_groundtruth_cluster(
    df: pd.DataFrame,
    model,
    **cfg
):
    cluster_col = cfg["cluster_col"]
    n_clusters = cfg["n_clusters"]
    hint = cfg["hint"]
    rng = cfg.get("rng", np.random.default_rng(42))
    n_samples = cfg.get("n_samples", 10)
    sample_size = cfg.get("sample_size", 20)
    category_col = cfg.get("category_col", "cluster_id")

    small_model = cfg.get("small_lm", None)
    _cluster_small_set = get_clustering("pairwise")

    assignment = _cluster_small_set(df, model, **cfg)
    
    cfg["n_clusters"] = n_clusters

    names_list = cfg["gt_names"]

    # print("Names list:", names_list)

    if cfg.get("verbose", None) != "class_assign":
        class_labels = assign_group_names_bipartite_matching(
            df=df, cluster_col=cluster_col, hint=hint,
            group_names=names_list, labels=assignment, model=model, true_label_col=cfg["true_label_col"])
    else:
        class_assignment = cfg.get("class_assign", None)
        if class_assignment == "majority_assignment":
            class_labels = assign_group_names_cluster_majority(
                df=df, cluster_col=cluster_col, hint=hint,
                group_names=names_list, labels=assignment, model=model)
        elif class_assignment == "direct_assign":
            class_labels = assign_group_names_topk_cluster(
                df=df, cluster_col=cluster_col, hint=hint,
                group_names=names_list, labels=assignment, model=model)
        elif class_assignment == "cluster_with_samples":
            class_labels = assign_group_names_cluster_with_samples(
                df=df, cluster_col=cluster_col, hint=hint,
                group_names=names_list, labels=assignment, model=model)
        elif class_assignment == "bipartite_matching":
            class_labels = assign_group_names_bipartite_matching(
                df=df, cluster_col=cluster_col, hint=hint,
                group_names=names_list, labels=assignment, model=model, true_label_col=cfg["true_label_col"])

    # with np.printoptions(formatter={'float_kind': lambda x: f"{x:.6f}"}):
        # print(W)
    # print(matching)

    # print(class_labels)
    # print(df[cfg["true_label_col"]].tolist())

    corr = sum(int(a == b) for a, b in zip(class_labels, df[cfg["true_label_col"]].tolist()))
    print(f"Corr = {corr} N = {len(df)}")

    return class_labels

@register_clustering("cluster_names_groundtruth_cluster_extend")
def cluster_by_names_groundtruth_cluster_extend(
    df: pd.DataFrame,
    model,
    **cfg
):
    n_clusters = cfg["n_clusters"]
    bucket_size = min(len(df), max(200, min(400, n_clusters * 10)))
    n = len(df)
    print(n, n_clusters)
    n_buckets = max(1, n // bucket_size)
    bucket_ids = np.arange(n) % n_buckets
    final_labels = pd.Series(index=df.index, dtype=object)

    for bid in range(n_buckets):
        mask = (bucket_ids == bid)
        df_bucket = df.iloc[mask]

        if len(df_bucket) == 0:
            continue

        bucket_labels = cluster_by_names_groundtruth_cluster(df_bucket, model, **cfg)
        final_labels.loc[df_bucket.index] = bucket_labels

    final_labels = final_labels.tolist()
    return final_labels

@register_clustering("cluster_names_groundtruth_few_shot")
def cluster_by_names_groundtruth_few_shot(
    df: pd.DataFrame,
    model,
    **cfg
):
    cluster_col = cfg["cluster_col"]
    n_clusters = cfg["n_clusters"]
    hint = cfg["hint"]
    rng = cfg.get("rng", np.random.default_rng(42))
    n_samples = cfg.get("n_samples", 10)
    # sample_size = cfg.get("sample_size", 50)
    sample_size = 50
    true_label_col = cfg.get("true_label_col", None)
    names_list = cfg["gt_names"]

    small_model = cfg.get("small_lm", None)

    sample = df.sample(sample_size)

    print("Names list:", names_list)

    labels = assign_group_names_topk_few_shot(
        df=df, cluster_col=cluster_col, hint=hint, group_names=names_list,
        sample=sample, labels_sample=sample[true_label_col], model=model,)
    print("Labels:", labels)

    labels = pd.Series(labels, index=df.index).drop(sample.index).tolist()
    df.drop(sample.index, inplace=True)

    print(len(labels))
    print(len(df))
    return labels

@register_clustering("cluster_names_groundtruth_few_shot_self")
def cluster_by_names_groundtruth_few_shot_self(
    df: pd.DataFrame,
    model,
    **cfg
):
    cluster_col = cfg["cluster_col"]
    n_clusters = cfg["n_clusters"]
    hint = cfg["hint"]
    rng = cfg.get("rng", np.random.default_rng(42))
    n_samples = cfg.get("n_samples", 10)
    sample_size = cfg.get("sample_size", 50)
    true_label_col = cfg.get("true_label_col", None)
    names_list = cfg["gt_names"]

    small_model = cfg.get("small_lm", None)

    sample = df.sample(sample_size)
    labels_sample = assign_group_names_topk(
        df=sample, cluster_col=cluster_col, hint=hint, group_names=names_list,
        model=small_model, top_k=1
    )
    print("Names list:", names_list)

    labels = assign_group_names_topk_few_shot(
        df=df, cluster_col=cluster_col, hint=hint, group_names=names_list,
        sample=sample, labels_sample=labels_sample, model=small_model,)
    print("Labels:", labels)

    labels = pd.Series(labels, index=df.index).drop(sample.index).tolist()
    df.drop(sample.index, inplace=True)

    return labels

@register_clustering("cluster_directly")
def cluster_directly(
    df: pd.DataFrame,
    model,
    **cfg
):
    cluster_col = cfg["cluster_col"]
    n_clusters = cfg["n_clusters"]
    hint = cfg["hint"]
    rng = cfg.get("rng", np.random.default_rng(42))
    n_samples = cfg.get("n_samples", 100)
    batch_size = cfg.get("batch_size", 100)
    true_label_col = cfg.get("true_label_col", None)

    samples = []
    for i in range(0, n_samples):
        samples.append(df.sample(batch_size))
    labels = get_clustering_assignment(
        samples = samples,
        cluster_col=cluster_col,
        n_clusters = n_clusters,
        hint=hint,
        model=model,)
    
    if cfg.get("verbose", None) == "direct_cluster":
        all_prec, all_rec = [], []
        from evaluate import micro_precision_recall
        for i in range(n_samples):
            if labels[i] == None:
                continue
            print(labels[i])
            result_df = pd.DataFrame(
                {
                    "ground_truth": samples[i][true_label_col].tolist(),
                    "prediction": labels[i]
                }
            )
            micro_f1, micro_prec, micro_rec = micro_precision_recall(result_df, "ground_truth", "prediction")
            all_prec.append(micro_prec)
            all_rec.append(micro_rec)
            cnt = [[0, 0], [0, 0]]
            for x in range(len(labels[i])):
                for y in range(len(labels[i])):
                    gt = (samples[i][true_label_col].iloc[x] == samples[i][true_label_col].iloc[x])
                    pred = (labels[i][x] == labels[i][y])
                    if labels[i][x] == -1 or labels[i][y] == -1:
                        pred = (1 - gt)
                    cnt[gt][pred] += 1
        acc = (cnt[0][0] + cnt[1][1]) / (cnt[0][0] + cnt[0][1] + cnt[1][0] + cnt[1][1])
        prec = (cnt[1][1]) / (cnt[0][1] + cnt[1][1]) if (cnt[0][1] + cnt[1][1]) else 0
        rec = (cnt[1][1]) / (cnt[1][0] + cnt[1][1]) if (cnt[1][0] + cnt[1][1]) else 0
        with open(cfg["log_file"], "a") as f:
            print(f"batch_size: {batch_size}", file=f)
            print(f"Cluster Prec = {sum(all_prec) / len(all_prec)} Rec = {sum(all_rec) / len(all_rec)}", file=f)
            print(f"Label Acc = {acc} Prec = {prec} Rec = {rec}", file=f)
    return [0] * len(df)

if __name__ == "__main__":
    import numpy as np
    from expr.experiment import Experiment, make_out
    from expr.Pairwise import pairwise
    from evaluate import summarize

    for (i, dataset) in enumerate([
                    # 'ag_news',
                    # 'blurb_d1',
                    # 'clinc',
                    # 'dbpedia_14',
                    # 'massive',
                    # 'mtop',
                    # 'goemo',
                    # 'arxiv_s2s_full_38',
                    # 'bioRxiv_s2s_full_25',
                    # "medRxiv_s2s_full_51",
                    # "asap",
                    # "sentiment",
                    # "ticket_support",
                    # "yelp",
                    # "amazon"
                    ]):
        small_lm = "azure/gpt-4.1-nano"
        expr = Experiment(dataset, small_lm=small_lm)
        expr.cfg["rng"] = np.random.default_rng(42)

        # expr.cfg["n_datapoints"] = 1000
        expr.cfg["n_sample_sets"] = 1
        # expr.cfg["method"] = "cluster_names_groundtruth_batch"
        # expr.cfg["sample_size"] = 80
        # expr.cfg["batch_size"] = 60
        expr.cfg["method_small_set"] = "pairwise"
        expr.cfg["use_constraints"] = True
        expr.cfg["n_samples"] = 800
        expr.cfg["n_cluster_trials"] = 10
        expr.cfg["out_file"] = make_out(expr.cfg)

        expr.run()