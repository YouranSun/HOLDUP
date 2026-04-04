import pandas as pd
import numpy as np
import lotus
from lotus.settings import settings
from collections import Counter, defaultdict

from packages.PCKMeans import PCKMeans

from expr.clustering_factory import register_clustering, get_clustering

from labels.pairwise import pairwise_labels_from_pairs
from expr.cluster_names import assign_group_names_topk
from expr.Classification import classify_with_rubrics
from assign.scores import assign_scores_tournament

from utils.utils import best_batch_size

@register_clustering("scoring")
def scoring(
    df: pd.DataFrame,
    model,
    **cfg
):
    cluster_col = cfg["cluster_col"]
    n_clusters = cfg["n_clusters"]
    scoring_goal = cfg["scoring_goal"]
    rng = cfg.get("rng", np.random.default_rng(42))
    group_names = cfg["gt_names"]

    small_model = cfg.get("small_lm", None)
    _cluster_small_set = get_clustering("pairwise")

    assignment = _cluster_small_set(df, small_model, **cfg)

    scores, matching, W = assign_scores_tournament(
        df=df,
        cluster_col=cluster_col,
        scoring_goal=scoring_goal,
        group_names=group_names,
        labels=assignment,
        model=model,
        rng=rng,
        true_label_col =cfg["true_label_col"]
    )
    sum_var = 0
    for i in range(n_clusters):
        for j in range(i + 1, n_clusters):
            sum_var += W[i, j] * W[j, i]
    if sum_var >= 1000:
        row_by_row = get_clustering("classify_with_rubrics")
        labels = row_by_row(df=df, model=model, **cfg)

        scores = labels
    return scores

@register_clustering("scoring_extend")
def scoring_extend(
    df: pd.DataFrame,
    model,
    **cfg
):
    n_clusters = cfg["n_clusters"]
    bucket_size = best_batch_size(df, n_clusters)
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

        bucket_labels = scoring(df_bucket, model, **cfg)
        final_labels.loc[df_bucket.index] = bucket_labels

    final_labels = final_labels.tolist()
    return final_labels, cfg["gt_names"]