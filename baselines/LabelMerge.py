import pandas as pd
import numpy as np


from prompt.task_instructions import generate_potential_labels_few_shot_formatter, aggregate_name_formatter
from utils.utils import safe_json_loads
from assign.group_names import assign_group_names_topk


from expr.clustering_factory import register_clustering

def generate_potential_labels_few_shot(
    batches,
    cluster_col,
    hint,
    few_shot_labels,
    model
):
    messages = []
    for df in batches:
        message = generate_potential_labels_few_shot_formatter(df[cluster_col].tolist(), hint)
        messages.append(message)


    lm_output = model(messages, show_progress_bar=True)

    all_labels = []
    for i in range(0, len(batches)):
        try:
            labels = safe_json_loads(lm_output.outputs[i])
        except Exception as e:
            labels = []
        all_labels.extend(labels)
    return all_labels

def aggregate_names(cluster_names: list[str], hint: str, n_clusters: int, model):
    message = aggregate_name_formatter(cluster_names, n_clusters)
    lm_output = model([message], show_progress_bar=True)
    labels = safe_json_loads(lm_output.outputs[0])
    return labels


@register_clustering("LabelMerge")
def LabelMerge(
    df: pd.DataFrame,
    model,
    **cfg
):
    hint = cfg["hint"]
    n_clusters = cfg["n_clusters"]
    cluster_col = cfg["cluster_col"]
    batch_size = cfg.get("batch_size", 32)


    all_labels = []

    N = len(df)
    num_batches = (N + batch_size - 1) // batch_size

    batches = []

    for b in range(num_batches):
        batch_df = df.iloc[b * batch_size : min(N, (b + 1) * batch_size)]
        batches.append(batch_df)

    all_labels = generate_potential_labels_few_shot(
        batches=batches,
        cluster_col=cluster_col,
        hint=hint,
        few_shot_labels=all_labels,
        model=model
    )

    unique_labels = list(set(all_labels))

    final_labels = aggregate_names(
        cluster_names=unique_labels,
        hint=hint,
        n_clusters=n_clusters,
        model=model
    )

    assigned_clusters = assign_group_names_topk(
        df=df,
        cluster_col=cluster_col,
        hint=hint,
        group_names=final_labels,
        model=model
    )

    return assigned_clusters


if __name__ == "__main__":
    import numpy as np
    from expr.experiment import Experiment, make_out
    for dataset in [
                    # 'ag_news',
                    # 'blurb_d1',
                    # 'arxiv_s2s_full_38',
                    # 'bioRxiv_s2s_full_25',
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
        expr.cfg["method"] = "LabelMerge"
        expr.cfg["out_file"] = make_out(expr.cfg)

        expr.run()