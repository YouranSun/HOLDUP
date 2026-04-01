import pandas as pd
import numpy as np
import lotus
from lotus.settings import settings

from utils import sample_small_set

from expr.clustering_factory import register_clustering, get_clustering

from labels.pairwise import pairwise_labels_from_pairs_halves, pairwise_labels_from_pairs_halves_batches
from assign.small_set import assign_from_small_set_labels, assign_from_small_set_embeddings


from evaluate import summarize, micro_precision_recall, macro_precision_recall, pairwise_precision_recall, cluster_majority_accuracy

@register_clustering("overlap")
def overlap(
    df: pd.DataFrame,
    model,
    **cfg,
):
    n = len(df)
    cluster_col = cfg["cluster_col"]
    n_clusters = cfg["n_clusters"]
    hint = cfg["hint"]
    rng = cfg.get("rng", np.random.default_rng(42))
    small_set_size = min(cfg.get("small_set_size", 100), len(df))
    true_label_col = cfg.get("true_label_col")
    sim_threshold = cfg.get("sim_threshold", 1)
    print("small_set_size", small_set_size)


    small_model = cfg.get("small_lm", None)

    _cluster_small_set = get_clustering(cfg.get("method_small_set"))
    small_set = sample_small_set(df, true_label_col, small_set_size, rng=rng)
    rest_set = df.loc[df.index.difference(small_set.index)]
    small_set = small_set.reset_index(drop=True)
    rest_set = rest_set.reset_index(drop=True)
    # small_set = df
    labels_small_set = _cluster_small_set(small_set, model, **cfg)

    labels = pairwise_labels_from_pairs_halves(rest_set, small_model, small_set, labels_small_set, **cfg)
    # labels = pairwise_labels_from_embeddings(df, small_model, constraints, **cfg)

    # coappear = np.zeros((n_clusters, n), dtype=int)
    # cooccur = np.zeros((n_clusters, n), dtype=int)

    n1 = len(small_set)
    n2 = len(rest_set)
    coappear = np.zeros((n1, n2), dtype=float)
    cooccur = np.zeros((n1, n2), dtype=float)
    dist = np.zeros((n1, n2), dtype=float)

    assignment = []

    for (i, j, val) in labels:
        # if val:
            # print(i, j, val, df.iloc[j][true_label_col])
        # print(i, j)
        cooccur[i, j] += 1
        coappear[i, j] += val

    for i in range(0, n1):
        for j in range(0, n2):
            dist[i, j] = 1 - 1.0 * coappear[i, j] / cooccur[i, j]

    vals = np.array(dist)
    pos_mask = np.array([
        [small_set.iloc[i][true_label_col] == df.iloc[j][true_label_col] 
        for j in range(n2)]
        for i in range(n1)
    ])
    neg_mask = np.array([
        [small_set.iloc[i][true_label_col] != df.iloc[j][true_label_col] 
        for j in range(n2)]
        for i in range(n1)
    ])
    bins = np.arange(0.0, 1.0 + 0.1, 0.1)
    hist, edges = np.histogram(vals, bins=bins)
    pos_hist, _ = np.histogram(vals[pos_mask], bins=bins)
    neg_hist, _ = np.histogram(vals[neg_mask], bins=bins)
    print(pos_hist.tolist())
    print(neg_hist.tolist())

    for j in range(n2):
        dist_clusters = np.zeros(n_clusters, dtype=float)
        cnt_clusters = np.zeros(n_clusters, dtype=int)

        for i in range(n1):
            if cooccur[i, j] > 0:
                c = labels_small_set[i]
                dist_clusters[c] += coappear[i, j]
                cnt_clusters[c] += cooccur[i, j]

        mask = cnt_clusters > 0
        dist_clusters[mask] /= cnt_clusters[mask]
        dist_clusters[~mask] = np.inf

        print(rest_set.iloc[j][true_label_col])
        print(dist_clusters.tolist())

        assignment.append(dist_clusters.argmax())

    print(small_set[true_label_col].tolist())
    print(labels_small_set)
    print(rest_set[true_label_col].tolist())
    print(assignment)
    print(n1, n2)
    result_df = pd.DataFrame({
        "groundtruth": rest_set[true_label_col].tolist(),
        "output_clusters": assignment
    })

    macro_prec, macro_rec, macro_f1 = macro_precision_recall(result_df, "groundtruth", "output_clusters")
    micro_prec, micro_rec, micro_f1 = micro_precision_recall(result_df, "groundtruth", "output_clusters")
    pairw_prec, pairw_rec, pairw_f1 = pairwise_precision_recall(result_df, "groundtruth", "output_clusters")
    acc = cluster_majority_accuracy(result_df, "groundtruth", "output_clusters")
    metrics = {
        "macro_p": macro_prec, "macro_r": macro_rec, "macro_f1": macro_f1,
        "micro_p": micro_prec, "micro_r": micro_rec, "micro_f1": micro_f1,
        "pairw_p": pairw_prec, "pairw_r": pairw_rec, "pairw_f1": pairw_f1,
        "acc": acc
    }

    print(f"Macro F1={metrics['macro_f1']:.4f}  Micro F1={metrics['micro_f1']:.4f}  "
        f"Pairwise F1={metrics['pairw_f1']:.4f}  Acc={metrics['acc']:.4f}")
    return assignment

@register_clustering("overlap_batches")
def overlap_batches(
    df: pd.DataFrame,
    model,
    **cfg,
):
    n = len(df)
    cluster_col = cfg["cluster_col"]
    n_clusters = cfg["n_clusters"]
    hint = cfg["hint"]
    rng = cfg.get("rng", np.random.default_rng(42))
    small_set_size = min(cfg.get("small_set_size", 100), len(df))
    true_label_col = cfg.get("true_label_col")
    sim_threshold = cfg.get("sim_threshold", 1)
    batch_size = cfg.get("batch_size", 10)

    print("small_set_size", small_set_size)

    small_model = cfg.get("small_lm", None)

    _cluster_small_set = get_clustering(cfg.get("method_small_set"))
    small_set = sample_small_set(df, true_label_col, small_set_size, rng=rng)
    rest_set = df.loc[df.index.difference(small_set.index)]

    labels_small_set = _cluster_small_set(small_set, model, **cfg)

    n1 = len(small_set)

    perm = rng.permutation(len(rest_set))
    rest_shuffled = rest_set.iloc[perm]
    batches = [
        rest_shuffled.iloc[i:i + batch_size]
        for i in range(0, len(rest_shuffled), batch_size)
    ]

    idx_small = small_set.index
    idx_small_map = {v: i for i, v in enumerate(idx_small)}

    all_assignments = []

    labels_batches = pairwise_labels_from_pairs_halves_batches(batch, small_model, small_set, labels_small_set, **cfg)

    for batch, labels in zip(batches, labels_batches):
        batch_assignment = assign_from_small_set_labels(small_set, labels_small_set, batch, labels, n_clusters)


        batch_result = pd.DataFrame({
            "index": batch.index.values,
            "assignment": batch_assignment,
        })
        all_assignments.append(batch_result)

    assignment_df = pd.concat(all_assignments, ignore_index=True).set_index("index")
    labels_rest.update(assignment_df["assignment"])

    assignment_df = (
        pd.concat(all_assignments, ignore_index=True)
          .sort_values("index")
          .reset_index(drop=True)
    )

    assignment = assignment_df["assignment"].tolist()

    return assignment

@register_clustering("overlap_batches_filtered")
def overlap_batches_filtered(
    df: pd.DataFrame,
    model,
    **cfg,
):
    cluster_col = cfg["cluster_col"]
    n_clusters = cfg["n_clusters"]
    rng = cfg.get("rng", np.random.default_rng(42))
    small_set_size = min(cfg.get("small_set_size", 100), len(df))
    true_label_col = cfg.get("true_label_col")
    sim_threshold = cfg.get("sim_threshold", 1)
    batch_size = cfg.get("batch_size", 10)

    small_model = cfg.get("small_lm", None)

    _cluster_small_set = get_clustering(cfg.get("method_small_set"))
    small_set = sample_small_set(df, true_label_col, small_set_size, rng=rng)
    rest_set = df.loc[df.index.difference(small_set.index)]

    labels_small_set = _cluster_small_set(small_set, model, **cfg)
    labels_small = pd.Series(labels_small_set, index=small_set.index)

    print("small_set")
    print(labels_small_set.tolist())
    print(small_set[true_label_col].tolist())

    n1 = len(small_set)

    labels_rest_list = assign_from_small_set_embeddings(small_set, labels_small_set, rest_set, n_clusters, cluster_col, sim_threshold, true_label_col)
    labels_rest = pd.Series(labels_rest_list, index=rest_set.index)
    rest_unassigned = rest_set.loc[labels_rest == -1]

    rest_assigned = rest_set.loc[labels_rest != -1]
    temp_df = pd.DataFrame({
        "groundtruth": rest_assigned[true_label_col].tolist(),
        "output_clusters": labels_rest[labels_rest != -1].tolist()
    })
    print(rest_assigned[true_label_col].tolist())
    print(labels_rest[labels_rest != -1].tolist())
    micro_f1, micro_p, micro_r = micro_precision_recall(temp_df, "groundtruth", "output_clusters")
    print(micro_f1, micro_p, micro_r)
    print(len(rest_unassigned))
    # exit()

    if len(rest_unassigned) > 0:
        perm = rng.permutation(len(rest_unassigned))
        rest_shuffled = rest_unassigned.iloc[perm]
        batches = [
            rest_shuffled.iloc[i:i + batch_size]
            for i in range(0, len(rest_shuffled), batch_size)
        ]

        idx_small = small_set.index
        idx_small_map = {v: i for i, v in enumerate(idx_small)}

        all_assignments = []

        labels_batches = pairwise_labels_from_pairs_halves_batches(batches, small_model, small_set, labels_small_set, **cfg)

        for batch, labels in zip(batches, labels_batches):
            batch_assignment = assign_from_small_set_labels(small_set, labels_small_set, batch, labels, n_clusters)

            print("batch")
            print(batch_assignment)
            print(batch[true_label_col].tolist())

            batch_result = pd.DataFrame({
                "index": batch.index.values,
                "assignment": batch_assignment,
            })
            all_assignments.append(batch_result)
    
    small_model.snapshot_stats("assign")

    labels_all = pd.concat([labels_small, labels_rest])
    labels_all = labels_all.loc[df.index]

    return labels_all.tolist()

if __name__ == "__main__":
    import numpy as np
    from expr.experiment import Experiment, make_out
    from expr.Pairwise import pairwise
    from expr.embedding import cluster_embedding
    from evaluate import summarize

    total_results = {}

    for dataset in [
                    # 'ag_news',
                    # 'blurb',
                    'arxiv_s2s_full_38',
                    # 'bioRxiv_s2s_full_25',
                    # "medRxiv_s2s_full_51",
                    # 'clinc',
                    # 'dbpedia_14',
                    # 'massive',
                    # 'mtop',
                    # 'goemo',
                    ]:
        small_lm = "azure/gpt-4.1-nano"
        prev_assignment = None
        expr = Experiment(dataset, small_lm = small_lm)
        n_datapoints = 1000
        small_set_size = 200
        sample_size = 80
        n_samples = 00
    
        expr = Experiment(dataset, small_lm = small_lm)
        expr.cfg["rng"] = np.random.default_rng(42)

        expr.cfg["n_datapoints"] = n_datapoints
        expr.cfg["n_sample_sets"] = 1

        expr.cfg["method_small_set"] = "pairwise"
        expr.cfg["n_samples"] = n_samples
        expr.cfg["small_set_size"] = small_set_size
        expr.cfg["sample_size"] = sample_size
        expr.cfg["use_constraints"] = True
        expr.cfg["n_cluster_trials"] = 10

        expr.cfg["method"] = "overlap_batches_filtered"
        expr.cfg["batch_size"] = 10
        expr.cfg["first_half_size"] = 70
        expr.cfg["second_half_size"] = 10
        expr.cfg["sim_threshold"] = 0.001
       
        expr.cfg["out_file"] = make_out(expr.cfg)

        expr.run()