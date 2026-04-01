import pandas as pd
import numpy as np
import math
import lotus
from lotus.settings import settings

from packages.PCKMeans import PCKMeans

from expr.clustering_factory import register_clustering, get_clustering

from labels.pairwise import pairwise_labels_from_pairs, pairwise_labels_from_single, pairwise_labels_from_clustering

def average_distance(W, A, B):
    return np.mean([W[i][j] for i in A for j in B])

def vote_labels_to_constraints(df, dist, **cfg):
    n = len(df)
    threshold = cfg.get("threshold", 0.8)
    
    partial_dist = np.zero((n, n), dtype=float)
    ml_pairs, cl_pairs, fuzzy_pairs = [], [], []
  
    for x in range(0, n):
        for y in range(x + 1, n):
            if dist[x, y] > threshold:
                ml_pairs.append((x, y))
            elif 1 - dist[x, y] > threshold:
                cl_pairs.append((x, y))
            else:
                fuzzy_pairs.append((x, y))

    all_pairs = [(p, "ml") for p in ml_pairs] + [(p, "cl") for p in cl_pairs]

    for (x, y) in fuzzy_pairs:
        partial_dist[x, y] = dist[x, y]
    return all_pairs, dist, partial_dist


def local_search_fixed_k(X: np.ndarray, k: int, max_iter=100):
    n = X.shape[0]
    labels = np.random.randint(0, k, size=n)
    cluster_size = np.bincount(labels, minlength=k)

    sums = np.zeros((n, k), dtype=float)
    for v in range(n):
        for u in range(n):
            if u == v:
                continue
            sums[v, labels[u]] += X[v, u]

    best_labels = labels.copy()
    best_total_cost = total_cost = compute_total_cost_numpy(X, labels)

    for it in range(max_iter):
        changed = False

        for v in range(n):
            a = labels[v]
            base = 2 * sums[v, a] - (cluster_size[a] - 1)
            best_delta = 1
            best_c = a

            for c in range(k):
                if c == a:
                    continue
                delta = (2 * sums[v, c] - cluster_size[c]) - base
                if delta < best_delta:
                    best_delta = delta
                    best_c = c

            if best_c == a:
                continue

            b = best_c
            labels[v] = b
            changed = True
            total_cost += 2 * best_delta
            cluster_size[a] -= 1
            cluster_size[b] += 1

            for u in range(n):
                if u == v:
                    continue
                x = X[u, v]
                sums[u, a] -= x
                sums[u, b] += x

        if not changed:
            break

        if total_cost < best_total_cost:
            best_total_cost = total_cost
            best_labels = labels.copy()

    diffs = np.zeros(n, dtype=float)
    for i in range(n):
        intra_dist = sums[i, best_labels[i]]
        inter_dist = min(sums[i, j] for j in range(k) if j != best_labels[i])
        diffs[i] = inter_dist - intra_dist 

    return best_total_cost, best_labels, diffs


def compute_total_cost_numpy(X_np, labels):
    n = X_np.shape[0]
    total = 0.0
    for v in range(n):
        for u in range(n):
            if u == v:
                continue
            if labels[u] == labels[v]:
                total += X_np[v, u]
            else:
                total += 1 - X_np[v, u]
    return total

@register_clustering("pairwise")
def pairwise(df: pd.DataFrame, model, **cfg):
    n = len(df)
    n_clusters = min(cfg["n_clusters"], n)
    sample_size = min(cfg.get("sample_size", 20), n)
    n_cluster_trials = cfg.get("n_cluster_trials", 10)

    print(f"n_datapoints={n} sample_size={sample_size}")
    small_model = cfg["small_lm"]

    idx = df.index
    idx_map = {v:i for i,v in enumerate(idx)}

    coappear_np = np.zeros((n, n), dtype=float)
    cooccur_np = np.zeros((n, n), dtype=int)

    constraints = [(i, j) for i in range(len(df)) for j in range(len(df)) if i < j]
    type_label = cfg.get("type_label", "sample")
    
    # if type_label == "pair":
        # import random
        # constraints = random.sample(constraints, k=len(constraints) / 10)
    if type_label == "clustering":
        cfg["sample_size"] = n_clusters * 2

    best_assignments = []

    max_n_samples = cfg["n_samples"]
    cfg_labels = cfg.copy()
    cfg_labels["last_n_samples"] = 0
    for n_samples in range(50, max_n_samples+1, 50):
    # for n_samples in [max_n_samples]:
        cfg_labels["n_samples"] = n_samples

        if type_label == "sample":
            labels = pairwise_labels_from_pairs(df, small_model, constraints, **cfg_labels)
        elif type_label == "pair":
            labels = pairwise_labels_from_single(df, model, **cfg_labels)
        elif type_label == "no_transitive_closure":
            labels = pairwise_labels_from_pairs(df, small_model, constraints, **cfg_labels)
        else:
            labels = pairwise_labels_from_clustering(df, model, constraints, **cfg_labels)

        for i, j, val in labels:
            x, y = idx_map[i], idx_map[j]
            cooccur_np[x, y] += 1
            cooccur_np[y, x] += 1
            coappear_np[x, y] += val
            coappear_np[y, x] += val

        no_times_edge_sampled = np.mean(cooccur_np[cooccur_np > 0])

        dist = np.ones_like(coappear_np, dtype=float)
        mask = cooccur_np > 0
        dist[mask] = 1 - coappear_np[mask] / cooccur_np[mask]

        method="LocalSearch"
        best_assignment = None
        best_score = None

        if method == "LocalSearch":
            for it in range(n_cluster_trials):
                total_cost, assignment, diffs = local_search_fixed_k(dist, n_clusters)
                if best_assignment is None or total_cost < best_score:
                    best_assignment, best_score, best_diffs = assignment, total_cost, diffs
            
            unique_labels, unique_counts = np.unique(best_assignment, return_counts=True)
            p_moves = 0
            for i in range(n):
               p = np.exp(sum([-0.5*no_times_edge_sampled*(best_diffs[i]/c)**2 for c in unique_counts]))
               p_moves += p

        best_assignments.append((best_assignment, best_score))
        cfg_labels["last_n_samples"] = n_samples

        
        from evaluate import micro_precision_recall
        true_label_col = cfg["true_label_col"]
        result_df = pd.DataFrame({
            "groundtruth": df[true_label_col].tolist(),
            "output_clusters": best_assignment
        })
        micro_prec, micro_rec, micro_f1 = micro_precision_recall(result_df, "groundtruth", "output_clusters")
        print(n_samples, micro_prec, p_moves)
        # print(best_assignment)

        if cfg.get("verbose", None) in ["iter_model", "sample_size", "batch_size", "batch_sample"]:
            total_cost = small_model.stats.virtual_usage.total_cost
            with open(cfg["log_file"], "a") as f:
                if cfg["verbose"] == "iter_model":
                    f.write(f"Model: {small_model.model} Iter: {n_samples} Acc: {micro_prec} Cost: {total_cost} P_move: {p_moves}\n")
                elif cfg["verbose"] == "sample_size":
                    f.write(f"Sample: {cfg['sample_size']} Iter: {n_samples} Acc: {micro_prec} Cost: {total_cost} P_move: {p_moves}\n")
                elif cfg["verbose"] == "batch_size":
                    f.write(f"Batch: {cfg['n_datapoints']} Iter: {n_samples} Acc: {micro_prec} Cost: {total_cost} P_move: {p_moves}\n")
                elif cfg["verbose"] == "batch_sample":
                    f.write(f"Batch: {cfg['n_datapoints']} Sample: {cfg['sample_size']} Iter: {n_samples} Acc: {micro_prec} Cost: {total_cost} P_move: {p_moves}\n")

        if p_moves < min(len(df) * 0.25, 40) and cfg.get("verbose", None) not in ["iter_model", "sample_size", "batch_size", "batch_sample"]:
            break
            
        if type_label == "pair":
            break

    if cfg.get("verbose", None) in ["pairwise_labels"]:
        cnt = [[0, 0], [0, 0]]
        with open(cfg["log_file"], "a") as f:
            true_label_col = cfg["true_label_col"]
            tot_err = 0
            for x in range(n):
                for y in range(x + 1, n):
                    eq = (df[true_label_col][x] == df[true_label_col][y])
                    pred = (1 - dist[x, y])
                    tot_err += math.fabs(eq - pred)
                    cnt[eq][1] += pred
                    cnt[eq][0] += (1 - pred)
                    # cnt[eq][0] += cooccur_np[x, y] - coappear_np[x, y]
                    # cnt[eq][1] += coappear_np[x, y]
            acc = (cnt[0][0] + cnt[1][1]) / (cnt[0][0] + cnt[0][1] + cnt[1][0] + cnt[1][1])
            prec = (cnt[1][1]) / (cnt[0][1] + cnt[1][1])
            rec = (cnt[1][1]) / (cnt[1][0] + cnt[1][1])
            f.write(f"Acc = {acc}, Prec = {prec}, Rec = {rec} Mean err = {tot_err * 2 / (n * (n - 1))}\n")

    best_assignment = best_assignments[-1][0]
    return best_assignment

if __name__ == "__main__":
    import numpy as np
    from expr.experiment import Experiment, make_out
    from expr.embedding import cluster_embedding
    from evaluate import summarize
    from utils import best_batch_size
    from expr.datasets import DATASETS

    total_results = {}

    for dataset in [
                    'ag_news',
                    # 'blurb',
                    # 'arxiv_s2s_full_38',
                    # 'bioRxiv_s2s_full_25',
                    # "medRxiv_s2s_full_51",
                    # 'clinc',
                    # 'dbpedia_14',
                    # 'massive',
                    # 'mtop',
                    # 'goemo',
                    ]:
        max_n_samples = 20000
        step = 100
        first_time_run = False
        # n_samples = max_n_samples
        # first_time_run = True
        small_lm = "azure/gpt-4.1-nano"
        prev_assignment = None
        expr = Experiment(dataset, small_lm = small_lm)
        small_set_size = best_batch_size(None, len(DATASETS[dataset]["gt_names"]))
        # small_set_size = 200
        sample_size = 80
        # summary_path = "output/summary/" + dataset + '-' + (str)(small_set_size) + '-' + (str)(sample_size)+ '-' + expr.small_lm.model.replace('/', '-') + ".txt"
        # with open(summary_path, "w") as f:
        #     f.close()
        for n_samples in [max_n_samples]:
        # for n_samples in [step, step * 2, max_n_samples]:
        # for n_samples in [max_n_samples] + list(range(step, max_n_samples, step)):
        # for n_samples in [800]:
        # for n_samples in list(range(step, max_n_samples, step)) + [max_n_samples]:
        # for n_iterations in range(1, 51, 10):
                
            # for small_set_size in [50, 100, 200, 500]:
                expr = Experiment(dataset, small_lm = small_lm)
                expr.cfg["rng"] = np.random.default_rng(42)
                expr.cfg["n_sample_sets"] = 1

                expr.cfg["n_datapoints"] = small_set_size
                expr.cfg["method"] = "pairwise"
                expr.cfg["small_set_size"] = small_set_size
                expr.cfg["sample_size"] = sample_size
                
                expr.cfg["n_samples"] = n_samples
                expr.cfg["use_constraints"] = False
                expr.cfg["out_file"] = make_out(expr.cfg)
                expr.run()
