import pandas as pd
import numpy as np
import math

from lotus.templates import task_instructions


from packages.LMCluster import get_cluster_names_lists
from packages.utils import get_multiple_samples
from utils.evaluate import summarize


from expr.clustering_factory import register_clustering, get_clustering

from assign.group_names import assign_group_names, assign_group_names_with_samples
from labels.rubrics import classification_rubrics
from utils.utils import safe_json_loads, sample_small_set

@register_clustering("classify_with_rubrics")
def classify_with_rubrics(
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

    rubrics = classification_rubrics(df, model, **cfg)
    print(rubrics)
    # rubrics = None

    labels = assign_group_names(df=df, cluster_col=cluster_col, hint=hint, group_names=names_list, model=model, rubrics=rubrics, )
    print("Labels:", labels)
    return labels

@register_clustering("classify_with_samples")
def classify_with_samples(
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

    labels = assign_group_names_with_samples(df=df, cluster_col=cluster_col, hint=hint, group_names=names_list, model=model)
    print("Labels:", labels)
    return labels