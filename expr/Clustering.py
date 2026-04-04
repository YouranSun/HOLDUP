import pandas as pd
import numpy as np

from expr.clustering_factory import register_clustering, get_clustering
from aggregate.group_names import aggregate_group_names
from assign.group_names import assign_group_names_bipartite_matching
from expr.cluster_names import cluster_by_names_groundtruth_cluster_extend
from utils.utils import sample_small_set, best_batch_size

@register_clustering("pairwise_extend")
def pairwise_extend(
    df: pd.DataFrame,
    model,
    **cfg
):
    cluster_col = cfg["cluster_col"]
    n_clusters = cfg["n_clusters"]
    hint = cfg["hint"]
    rng = cfg.get("rng", np.random.default_rng(42))
    true_label_col = cfg["true_label_col"]

    _cluster_small_set = get_clustering("pairwise")

    small_set_size = best_batch_size(df, n_clusters)
    small_set = sample_small_set(df, true_label_col, small_set_size, rng)
    rest_set = df.drop(index=small_set.index)
    
    small_set_reset = small_set.copy()
    small_set_reset["orig_index"] = small_set_reset.index
    small_set_reset = small_set_reset.reset_index()
    labels_small_set = _cluster_small_set(small_set_reset, model, **cfg)    

    cfg["n_clusters"] = n_clusters

    # group_names = aggregate_group_names(small_set, labels_small_set, n_clusters, cluster_col, hint, model)
    group_names = cfg["gt_names"]

    labels_small_set = assign_group_names_bipartite_matching(
        df=small_set, cluster_col=cluster_col, hint=hint,
        group_names=group_names, labels=labels_small_set, model=model, true_label_col=cfg["true_label_col"])

    rest_set_reset = rest_set.copy()
    rest_set_reset["orig_index"] = rest_set_reset.index
    rest_set_reset = rest_set_reset.reset_index()

    cfg_with_names = cfg.copy()
    cfg_with_names["gt_names"] = group_names
    
    if len(rest_set) > 0:
        labels_rest_set = cluster_by_names_groundtruth_cluster_extend(
            rest_set_reset,
            model,
            **cfg_with_names
        )
    else:
        labels_rest_set = []

    final_labels = [-1] * len(df)
    for row, label in zip(small_set_reset.itertuples(), labels_small_set):
        final_labels[row.orig_index] = label
    for row, label in zip(rest_set_reset.itertuples(), labels_rest_set):
        final_labels[row.orig_index] = label

    return final_labels

@register_clustering("pairwise_gen_labels_extend")
def pairwise_gen_labels_extend(
    df: pd.DataFrame,
    model,
    **cfg
):
    cluster_col = cfg["cluster_col"]
    n_clusters = cfg["n_clusters"]
    hint = cfg["hint"]
    rng = cfg.get("rng", np.random.default_rng(42))
    true_label_col = cfg["true_label_col"]

    _cluster_small_set = get_clustering("pairwise")

    small_set_size = best_batch_size(df, n_clusters)
    small_set = sample_small_set(df, true_label_col, small_set_size, rng)
    rest_set = df.drop(index=small_set.index)
    
    small_set_reset = small_set.copy()
    small_set_reset["orig_index"] = small_set_reset.index
    small_set_reset = small_set_reset.reset_index()
    labels_small_set = _cluster_small_set(small_set_reset, model, **cfg)    

    cfg["n_clusters"] = n_clusters

    if cfg.get("class_labels", None) is None:
        group_names = aggregate_group_names(small_set, labels_small_set, n_clusters, cluster_col, hint, model)
    else:
        group_names = cfg["class_labels"]

    labels_small_set = assign_group_names_bipartite_matching(
        df=small_set, cluster_col=cluster_col, hint=hint,
        group_names=group_names, labels=labels_small_set, model=model, true_label_col=cfg["true_label_col"])

    rest_set_reset = rest_set.copy()
    rest_set_reset["orig_index"] = rest_set_reset.index
    rest_set_reset = rest_set_reset.reset_index()
    
    if len(rest_set) > 0:
        labels_rest_set = cluster_by_names_groundtruth_cluster_extend(
            rest_set_reset,
            model,
            **cfg
        )
    else:
        labels_rest_set = []

    final_labels = [-1] * len(df)
    for row, label in zip(small_set_reset.itertuples(), labels_small_set):
        final_labels[row.orig_index] = label
    for row, label in zip(rest_set_reset.itertuples(), labels_rest_set):
        final_labels[row.orig_index] = label

    return final_labels, group_names