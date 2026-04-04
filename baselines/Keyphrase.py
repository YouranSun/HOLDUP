import pandas as pd
import numpy as np

from lotus.templates import task_instructions



from baselines.embedding import cluster_embedding

from expr.clustering_factory import register_clustering, get_clustering

def extend_keyphrase(df, cluster_col, hint, model):
    messages = []

    for _, row in df.iterrows():
        msg = task_instructions.extend_keyphrase(
            text=row[cluster_col],
            hint=hint
        )
        messages.append(msg)

    lm_output = model(messages, show_progress_bar=True)

    keyphrases = []
    for i, out in enumerate(lm_output.outputs):
        text = df.iloc[i][cluster_col]
        keyphrase = str(out).strip()
        keyphrases.append(text + " " + keyphrase)

    df["keyphrase_extended"] = keyphrases
    return df

@register_clustering("Keyphrase")
def Keyphrase(
    df: pd.DataFrame,
    model,
    **cfg
):
    hint = cfg["hint"]
    n_clusters = cfg["n_clusters"]
    cluster_col = cfg["cluster_col"]
    cluster_by_embedding = get_clustering("embedding")

    df = extend_keyphrase(df, cluster_col, hint, model)

    cfg_embedding = cfg.copy()
    cfg_embedding['cluster_col'] = 'keyphrase_extended'
    
    labels = cluster_by_embedding(df, model, **cfg_embedding)

    return labels


if __name__ == "__main__":
    import numpy as np
    from expr.experiment import Experiment, make_out
    from expr.cluster_names import cluster_by_names_extend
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
        expr.cfg["rng"] = np.random.default_rng(42)
        expr.cfg["method"] = "Keyphrase"
        expr.cfg["out_file"] = make_out(expr.cfg)

        expr.run()