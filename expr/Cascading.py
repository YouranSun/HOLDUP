import pandas as pd
import numpy as np
import math

from expr.clustering_factory import register_clustering, get_clustering

from assign.group_names import assign_group_names_filtered_by_embeddings

from utils import sample_small_set, is_cheaper, best_batch_size

from prompt.assign_group_names_prompt import assign_group_names_formatter

def filter_threshold(
    labels_small_set,
    proxy_small_set,
    log_probs,
    target=0.9,
    true_labels=None,
):
    ranked = sorted(
        zip(range(len(log_probs)), log_probs),
        key=lambda x: (
            x[1] is None,
            -x[1] if x[1] is not None else 0.0,
        ),
    )
    correct = 0
    cnt = 0
    truth = 0
    threshold = 0.1

    for orig_idx, logp in ranked:
        label = proxy_small_set[orig_idx]
        truth += int(label == true_labels[orig_idx])
        correct += int(label == labels_small_set[orig_idx])
        cnt += 1

        print(label, correct, cnt, correct / cnt, truth / cnt, None if logp is None else math.exp(logp))

        if correct / cnt >= target and logp is not None:
            threshold = logp
            if cnt == len(labels_small_set):
                threshold = -np.inf

    return threshold

def estimate_logprob_threshold(
    small_set,
    labels_small_set,
    model,
    group_names,
    hint,
    cluster_col,
    target=0.9,
    true_label_col=None,
):
    messages = []

    for i in range(len(small_set)):
        message = assign_group_names_formatter(group_names, hint, small_set[cluster_col].iloc[i])
        messages.append(message)

    lm_output = model(
        messages,
        logprobs=True,
        show_progress_bar=True,
    )

    proxy_small_set = [-1] * len(small_set)
    confidence = [0] * len(small_set)

    for i in range(len(messages)):
        if lm_output.logprobs[i] is None:
            print(messages[i])
            import pdb
            pdb.set_trace()
        
        raw_out = lm_output.outputs[i]
        logp = lm_output.logprobs[i]
        try:
            label = int(raw_out)
        except Exception as e:
            label = -1

        if not (-1 <= label and label < len(group_names)):
            label = -1
    
        proxy_small_set[i] = label
        confidence[i] = logp[0].logprob if logp is not None else 0.0

    threshold = filter_threshold(labels_small_set, proxy_small_set, confidence, target, small_set[true_label_col].tolist())

    return threshold, proxy_small_set, confidence

def assign_group_names_filtered(
    df,
    model,
    group_names,
    hint,
    cluster_col,
    threshold,
    bucket_size
):
    labels = [-1 for i in range(len(df))]

    messages = []

    for i in range(len(df)):
        message = assign_group_names_formatter(group_names, hint, df[cluster_col].iloc[i])
        messages.append(message)

    lm_output = model(
        messages,
        logprobs=True,
        show_progress_bar=True,
    )

    
    scored = []

    for i in range(len(df)):
        logp = lm_output.logprobs[i][0] if lm_output.logprobs[i] else None
        raw_out = lm_output.outputs[i]
        try:
            label = int(raw_out)
        except Exception as e:
            label = -1

        if not (-1 <= label < len(group_names)):
            continue

        if logp is not None and logp.logprob >= threshold:
            scored.append((i, label, logp.logprob))

    max_labeled = max(0, len(df) - bucket_size)

    if len(scored) != len(df):
        if len(scored) > max_labeled:
            scored.sort(key=lambda x: x[2], reverse=True)
            scored = scored[:max_labeled]

    for i, label, _ in scored:
        labels[i] = label

    return labels

@register_clustering("cascading")
def cascading(df: pd.DataFrame, model, **cfg):
    cluster_col = cfg["cluster_col"]
    hint = cfg["hint"]
    rng = cfg.get("rng", np.random.default_rng(42))
    group_names = cfg["gt_names"]
    true_label_col = cfg.get("true_label_col")
    sim_threshold = cfg.get("sim_threshold", 1)

    n_clusters = cfg["n_clusters"]
    small_set_size = best_batch_size(df, n_clusters)
    print("small_set_size", small_set_size)

    small_model = cfg.get("small_lm", None)

    _cluster_small_set = get_clustering(cfg.get("method_small_set"))
    small_set = sample_small_set(df, true_label_col, small_set_size, rng)
    rest_set = df.drop(index=small_set.index)
    
    small_set_reset = small_set.copy()
    small_set_reset["orig_index"] = small_set_reset.index
    small_set_reset = small_set_reset.reset_index()
    rest_set_reset = rest_set.copy()
    rest_set_reset["orig_index"] = rest_set_reset.index
    rest_set_reset = rest_set_reset.reset_index()

    labels_small_set = _cluster_small_set(small_set_reset, model, **cfg)

    small_model.snapshot_stats("opt")
    model.snapshot_stats("opt")

    cas_model = small_model

    threshold, proxy_small_set, confidence = estimate_logprob_threshold(
        small_set=small_set_reset,
        labels_small_set=labels_small_set,
        model=cas_model,
        group_names=group_names,
        hint=hint,
        cluster_col=cluster_col,
        target=0.9,
        true_label_col=true_label_col
    )

    small_model.snapshot_stats("cas")
    model.snapshot_stats("cas")

    if is_cheaper("opt", "cas", [model, small_model]):
        print("ours is cheaper")
        labels_rest_set = [-1] * len(rest_set_reset)
        import pdb
        pdb.set_trace()
    else:
        labels_consistency = _cluster_small_set(small_set_reset, model, **cfg)
        consistent_mask = [labels_small_set[i] == labels_consistency[i] for i in range(len(small_set))]
        
        cor_consis = 0
        for i in range(len(small_set)):
            if consistent_mask[i]:
                cor_consis += (proxy_small_set[i] == labels_small_set[i])

        print(cor_consis, sum(consistent_mask))

        oracle_consis = sum(consistent_mask) / len(small_set)
        proxy_consis = cor_consis / sum(consistent_mask)

        import pdb
        pdb.set_trace()

        if proxy_consis >= 0.9 or proxy_consis >= oracle_consis:
            threshold = -np.inf
            bucket_size = 0
            import pdb
            pdb.set_trace()
        else:
            import pdb
            pdb.set_trace()
            bucket_size = best_batch_size(rest_set_reset, n_clusters)
            consistent_mask = np.array(consistent_mask)
            threshold = filter_threshold(
                labels_small_set=np.array(labels_small_set)[consistent_mask].tolist(),
                proxy_small_set=np.array(proxy_small_set)[consistent_mask].tolist(),
                log_probs=np.array(confidence)[consistent_mask].tolist(),
                target = 0.82,
                true_labels=small_set.loc[consistent_mask, true_label_col].tolist()
            )
            import pdb
            pdb.set_trace()

        labels_rest_set = assign_group_names_filtered(
            df=rest_set_reset,
            model=cas_model,
            group_names=group_names,
            hint=hint,
            cluster_col=cluster_col,
            threshold=threshold,
            bucket_size=bucket_size
        )

    corr, cnt = 0, 0
    for i in range(len(rest_set_reset)):
        if labels_rest_set[i] != -1:
            cnt += 1
            corr += (rest_set_reset[true_label_col].iloc[i] == labels_rest_set[i])
    print(f"Filter acc: {corr}/{cnt} = {0 if cnt == 0 else corr / cnt}")

    small_model.snapshot_stats(f"cas-{corr}-{cnt}")
    model.snapshot_stats(f"cas-{corr}-{cnt}")

    filtered_mask = [i for i, label in enumerate(labels_rest_set) if label == -1]
    filtered_df_reset = rest_set_reset.iloc[filtered_mask]
    filtered_df_reset.reset_index(drop=True)
    if len(filtered_df_reset) > 0:
        print(np.bincount(filtered_df_reset[true_label_col].tolist()))
        labels_filtered = _cluster_small_set(filtered_df_reset, model, **cfg)
        for idx, new_label in zip(filtered_mask, labels_filtered):
            labels_rest_set[idx] = new_label

    final_labels = [-1] * len(df)
    for row, label in zip(small_set_reset.itertuples(), labels_small_set):
        final_labels[row.orig_index] = label
    for row, label in zip(rest_set_reset.itertuples(), labels_rest_set):
        final_labels[row.orig_index] = label

    return final_labels


if __name__ == "__main__":
    import numpy as np
    from expr.experiment import Experiment, make_out
    from expr.Pairwise import pairwise
    from expr.cluster_names import cluster_by_names_groundtruth_cluster_extend
    from evaluate import summarize

    for (i, dataset) in enumerate([
                    # 'ag_news',
                    'blurb_d1',
                    # 'clinc',
                    # 'dbpedia_14',
                    # 'massive',
                    # 'mtop',
                    # 'goemo',
                    # 'arxiv_s2s_full_38',
                    # 'bioRxiv_s2s_full_25',
                    # "medRxiv_s2s_full_51",
                    ]):
        small_lm = "azure/gpt-4.1-nano"
        expr = Experiment(dataset, small_lm=small_lm)
        expr.cfg["rng"] = np.random.default_rng(42)

        expr.cfg["n_datapoints"] = 2000
        expr.cfg["n_sample_sets"] = 1
        expr.cfg["rng"] = np.random.default_rng(42)
        expr.cfg["method"] = "cascading"
        expr.cfg["sample_size"] = 80
        expr.cfg["batch_size"] = 50
        expr.cfg["method_small_set"] = "cluster_names_groundtruth_cluster_extend"
        expr.cfg["use_constraints"] = True
        expr.cfg["n_samples"] = 800
        expr.cfg["n_cluster_trials"] = 10
        expr.cfg["small_set_size"] = 200
        expr.cfg["out_file"] = make_out(expr.cfg)

        expr.run()
