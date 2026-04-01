import pandas as pd

from expr.clustering_factory import register_clustering

from labels.group_names import label_group_names_with_hint_lotus
from aggregate.group_names import aggregate_group_names_lotus
from assign.group_names_lotus import assign_group_names_lotus

@register_clustering("lotus")
def cluster_lotus(
    df: pd.DataFrame,
    model,
    **cfg
):
    cluster_col = cfg["cluster_col"]
    n_clusters = cfg["n_clusters"]
    hint = cfg["hint"]

    labels = label_group_names_with_hint_lotus(df=df, model=model, **cfg)
    model.snapshot_stats()
    group_names = aggregate_group_names_lotus(labels=labels, n_clusters=n_clusters, hint=hint)
    model.snapshot_stats()
    cluster_ids = assign_group_names_lotus(df=df, group_names=group_names, cluster_col=cluster_col, n_clusters=n_clusters, hint=hint)
    model.snapshot_stats()
    return cluster_ids

if __name__ == "__main__":
    import numpy as np
    from expr.experiment import Experiment, make_out

    for dataset in [
                    # 'ag_news',
                    'blurb_d1',
                    'arxiv_s2s_full_38',
                    'bioRxiv_s2s_full_25',
                    "medRxiv_s2s_full_51",
                    'clinc',
                    'dbpedia_14',
                    'massive',
                    'mtop',
                    'goemo',
                    ]:
        expr = Experiment(dataset, small_lm = "")
        expr.cfg["rng"] = np.random.default_rng(42)
        expr.cfg["n_datapoints"] = 1000
        expr.cfg["n_sample_sets"] = 1
        expr.cfg["method"] = "lotus"
        expr.cfg["out_file"] = make_out(expr.cfg)

        expr.run()