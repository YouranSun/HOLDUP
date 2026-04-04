import pandas as pd

from expr.clustering_factory import register_clustering

@register_clustering("embedding")
def cluster_embedding(
    df: pd.DataFrame,
    model,
    **cfg
):
    cluster_col = cfg["cluster_col"]
    n_clusters = cfg["n_clusters"]
    df = df.sem_index(cluster_col, "index").sem_cluster_by(cluster_col, n_clusters, model)
    return df['cluster_id'].tolist()

if __name__ == "__main__":
    import numpy as np
    from expr.experiment import Experiment, make_out

    for dataset in [
                    'ag_news',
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
        expr = Experiment(dataset, small_lm="")
        expr.cfg["rng"] = np.random.default_rng(42)
        expr.cfg["n_datapoints"] = 10000
        expr.cfg["n_sample_sets"] = 1
        expr.cfg["method"] = "embedding"
        expr.cfg["out_file"] = make_out(expr.cfg)

        expr.run()