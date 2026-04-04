import pandas as pd
import numpy as np
import math
import random

from expr.clustering_factory import register_clustering, get_clustering

from utils.utils import sample_small_set, is_cheaper, best_batch_size, compute_cost

from prompt.assign_group_names_prompt import assign_group_names_formatter

def proxy(
    df,
    model,
    group_names,
    hint,
    cluster_col,
):
    messages = []

    for i in range(len(df)):
        message = assign_group_names_formatter(group_names, hint, df[cluster_col].iloc[i])
        messages.append(message)

    lm_output = model(
        messages,
        logprobs=True,
        show_progress_bar=True,
    )

    log_probs = []
    for i in range(len(df)):
        if lm_output.logprobs[i] is None:
            print(messages[i])
            # import pdb
            # pdb.set_trace()
        
        logp = lm_output.logprobs[i][0].logprob if lm_output.logprobs[i] else None
        log_probs.append(logp)

    return lm_output.outputs, log_probs

def assign_group_names_by_budget(
    df,
    models,
    group_names,
    hint,
    cluster_col,
    budget,
    target,
    used,
    est_std_cost,
    small_set_size,
    oracle_cost,
    proxy_prices,
):
    labels = [-1 for i in range(len(df))]

    for proxy_model, price in zip(models, proxy_prices):
        if proxy_model == models[0] and (price * len(df) + used > budget or price * small_set_size > oracle_cost):
            continue

        outputs, log_probs = proxy(df, proxy_model, group_names, hint, cluster_col)

        proxy_model.snapshot_stats("cas")
        cas_cost = compute_cost("cas", [proxy_model])   
        used += cas_cost

        ranked = sorted(
            zip(range(len(log_probs)), log_probs),
            key=lambda x: (
                x[1] is None,
                -x[1] if x[1] is not None else 0.0,
                random.random(),
            ),
        )

        for i, (orig_idx, logp) in enumerate(ranked):
            raw_out = outputs[orig_idx]
            try:
                label = int(raw_out)
            except Exception as e:
                label = 0

            if not (0 <= label and label < len(group_names)):
                label = 0

            if math.ceil((len(df) - i) / small_set_size) * oracle_cost + used <= budget:
                break
            
            labels[orig_idx] = label
        
        break

    return labels

@register_clustering("cascading_budget")
def cascade_budget(df: pd.DataFrame, model, **cfg):
    cluster_col = cfg["cluster_col"]
    hint = cfg["hint"]
    rng = cfg.get("rng", np.random.default_rng(42))
    group_names = cfg["gt_names"]
    true_label_col = cfg.get("true_label_col")
    budget = cfg["budget"]
    target = cfg.get("target", None)

    n_clusters = cfg["n_clusters"]
    small_set_size = best_batch_size(df, n_clusters)


    small_model = cfg.get("small_lm", None)


    _cluster_small_set = get_clustering(cfg.get("method_batch"))
    small_set = sample_small_set(df, true_label_col, small_set_size, rng)
    rest_set = df.drop(index=small_set.index)
    
    small_set_reset = small_set.copy()
    small_set_reset["orig_index"] = small_set_reset.index
    small_set_reset = small_set_reset.reset_index()
    rest_set_reset = rest_set.copy()
    rest_set_reset["orig_index"] = rest_set_reset.index
    rest_set_reset = rest_set_reset.reset_index()

    labels_small_set, group_names = _cluster_small_set(small_set_reset, model, **cfg)
    model.snapshot_stats("opt")
    small_model.snapshot_stats("opt")
    used = std_cost = compute_cost("opt", [model, small_model])
    est_std_cost = std_cost * math.ceil(len(rest_set_reset) / small_set_size)

    cfg["class_labels"] = group_names

    proxy_prices = []
    for proxy_model in [model, small_model]:
        proxy_small_set, proxy_probs = proxy(small_set_reset, proxy_model, group_names, hint, cluster_col)
        proxy_model.snapshot_stats("proxy_est")
        proxy_est = compute_cost("proxy_est", [proxy_model]) / len(small_set_reset)
        used += proxy_est
        proxy_prices.append(proxy_est)

    labels_rest_set = [-1] * len(rest_set_reset)

    if budget is None or used + est_std_cost > budget:

        labels_rest_set = assign_group_names_by_budget(
            df=rest_set_reset,
            models=[model, small_model],
            group_names=group_names,
            hint=hint,
            cluster_col=cluster_col,
            budget=budget,
            target=target,
            used=std_cost + sum(proxy_prices) * len(small_set_reset),
            est_std_cost=est_std_cost,
            small_set_size=small_set_size,
            oracle_cost=std_cost,
            proxy_prices=proxy_prices,
        )

        corr, cnt = 0, 0
        for i in range(len(rest_set_reset)):
            if labels_rest_set[i] != -1:
                cnt += 1
                corr += (rest_set_reset[true_label_col].iloc[i] == labels_rest_set[i])

        small_model.snapshot_stats(f"cas-{corr}-{cnt}")
        model.snapshot_stats(f"cas-{corr}-{cnt}")

    filtered_mask = [i for i, label in enumerate(labels_rest_set) if label == -1]
    filtered_df_reset = rest_set_reset.iloc[filtered_mask]
    filtered_df_reset.reset_index(drop=True)
    if len(filtered_df_reset) > 0:
        labels_filtered, _ = _cluster_small_set(filtered_df_reset, model, **cfg)
        for idx, new_label in zip(filtered_mask, labels_filtered):
            labels_rest_set[idx] = new_label

    final_labels = [-1] * len(df)
    for row, label in zip(small_set_reset.itertuples(), labels_small_set):
        final_labels[row.orig_index] = label
    for row, label in zip(rest_set_reset.itertuples(), labels_rest_set):
        final_labels[row.orig_index] = label

    return final_labels
