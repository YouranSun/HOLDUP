import pandas as pd
import numpy as np
import lotus
from lotus.settings import settings
from collections import Counter, defaultdict

from packages.PCKMeans import PCKMeans

from expr.clustering_factory import register_clustering, get_clustering

from labels.pairwise import pairwise_labels_from_pairs
from expr.cluster_names import assign_group_names_topk
from expr.classification import classify_with_rubrics
from assign.scores import assign_scores_tournament

from utils import best_batch_size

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

    # print(small_model.model)
    # import pdb
    # pdb.set_trace()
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
    # inv = 0
    # for i in range(n_clusters):
    #     for j in range(i + 1, n_clusters):
    #         x = (matching[i] < matching[j])
    #         y = (W[i][j] > W[j][i])
    #         print(i, j, matching[i], matching[j], x, y)
    #         inv += (x != y)
    sum_var = 0
    for i in range(n_clusters):
        for j in range(i + 1, n_clusters):
            sum_var += W[i, j] * W[j, i]
    print(sum_var)
    # print(inv)
    # import pdb
    # pdb.set_trace()
    # if inv >= 200:
    if sum_var >= 100000:
        row_by_row = get_clustering("classify_with_rubrics")
        labels = row_by_row(df=df, model=model, **cfg)

        scores = labels

        # print(labels)

        # for c in range(n_clusters):
        #     idx = [i for i, a in enumerate(assignment) if a == c]
        #     if not idx:
        #         continue
        #     cluster_labels = [labels[i] for i in idx]
        #     print(cluster_labels)
        #     majority_label = Counter(cluster_labels).most_common(1)[0][0]
        #     for i in idx:
        #         scores[i] = majority_label

        # cluster_indices = defaultdict(list)
        # for i, a in enumerate(assignment):
        #     cluster_indices[a].append(i)

        # cluster_stats = []  # (cluster_id, margin, Counter)

        # for c in range(n_clusters):
        #     idx = cluster_indices.get(c, [])
        #     if not idx:
        #         continue

        #     cluster_labels = [labels[i] for i in idx]
        #     counts = Counter(cluster_labels)

        #     sorted_counts = counts.most_common()

        #     top1 = sorted_counts[0][1]
        #     top2 = sorted_counts[1][1] if len(sorted_counts) > 1 else 0
        #     margin = top1 - top2

        #     cluster_stats.append((c, margin, counts))

        # cluster_stats.sort(key=lambda x: x[1], reverse=True)

        # used_labels = set()
        # cluster_to_label = {}

        # for c, _, counts in cluster_stats:
        #     for label, _ in counts.most_common():
        #         if label not in used_labels:
        #             cluster_to_label[c] = label
        #             used_labels.add(label)
        #             break

        # for i, a in enumerate(assignment):
        #     if a in cluster_to_label:
        #         scores[i] = cluster_to_label[a]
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
    return final_labels

if __name__ == "__main__":
    import numpy as np
    from expr.experiment import Experiment, make_out
    from expr.Pairwise import pairwise
    from evaluate import summarize

    for it in range(0, 1):
        for (i, dataset) in enumerate([
            # "asap",
            # "ticket_support",
            "sentiment",
            # "yelp",
            # "amazon"
        ]):
            small_lm = "azure/gpt-4.1-nano"
            expr = Experiment(dataset, small_lm=small_lm)
            expr.cfg["rng"] = np.random.default_rng(42)

            expr.cfg["n_datapoints"] = 200
            expr.cfg["n_sample_sets"] = 5
            expr.cfg["method"] = "scoring_extend"
            expr.cfg["sample_size"] = 80
            expr.cfg["n_samples"] = 800
            expr.cfg["use_constraints"] = True
            expr.cfg["n_cluster_trials"] = 10
            expr.cfg["out_file"] = make_out(expr.cfg)

            expr.run()