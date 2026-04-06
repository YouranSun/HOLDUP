import pandas as pd
import numpy as np

from collections import Counter

from prompt.task_instructions import open_ended_inference_formatter, aggregate_name_by_freq_formatter
from utils.utils import safe_json_loads
from assign.group_names import assign_group_names_topk



from expr.clustering_factory import register_clustering

def open_ended_inference(
    df: pd.DataFrame,
    cluster_col: str,
    hint: str,
    model
):
    messages = []
    for item in df[cluster_col]:
        message = open_ended_inference_formatter(item, hint)
        messages.append(message)

    lm_output = model(messages, show_progress_bar=True)
    labels = []
    for i in range(0, len(df)):
        label = lm_output.outputs[i]
        labels.append(label)
    return labels

def aggregate_names_by_freq(
    subsets,
    hint: str,
    n_clusters: int,
    model
):
    message = aggregate_name_by_freq_formatter(subsets, hint, n_clusters)

    lm_output = model([message], show_progress_bar=True)

    names = safe_json_loads(lm_output.outputs[0])

    return names


def aggregate_names(cluster_names: list[str], hint: str, n_clusters: int, model):
    counter = Counter(cluster_names)
    freq_list = sorted(counter.items(), key=lambda x: -x[1])

    freq_list = [(name, freq) for name, freq in freq_list if freq > 1]

    if not freq_list:
        return {
            "subsets": [cluster_names],
            "freq_sorted": []
        }

    sorted_preds = [name for name, _ in freq_list]

    U = len(sorted_preds)
    subsets = []
    for k in range(U, 0, -1):
        subsets.append(sorted_preds[:k])

    aggregated_list = aggregate_names_by_freq(subsets, hint, n_clusters, model)

    return aggregated_list


@register_clustering("ZeroDL")
def ZeroDL(
    df: pd.DataFrame,
    model,
    **cfg
):
    hint = cfg['hint']
    n_clusters = cfg['n_clusters']
    cluster_col = cfg['cluster_col']
    cluster_names = open_ended_inference(df, cluster_col, hint, model)
    agg_names = aggregate_names(cluster_names, hint, n_clusters, model)
    labels = assign_group_names_topk(df=df, cluster_col=cluster_col, hint=hint, group_names=agg_names, model=model)
    return labels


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
        expr = Experiment(dataset, small_lm = "")
        expr.cfg["rng"] = np.random.default_rng(42)

        expr.cfg["n_datapoints"] = 1000
        expr.cfg["n_sample_sets"] = 1
        expr.cfg["rng"] = np.random.default_rng(42)
        expr.cfg["method"] = "ZeroDL"
        expr.cfg["out_file"] = make_out(expr.cfg)

        expr.run()