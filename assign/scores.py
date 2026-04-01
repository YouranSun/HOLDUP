from utils import safe_json_loads
from ortools.sat.python import cp_model
from prompt.scoring_prompt import compare_clusters_formatter
import numpy as np
import pandas as pd
import math
import random

def assign_scores_ilp(W):
    """
    Given a tournament weight matrix W where W[j][i] = number of times
    cluster i was preferred over cluster j, find the optimal assignment
    of clusters to score positions (0..n-1) that minimizes the total
    weight of backward edges.

    A backward edge exists when cluster i is ranked higher than j
    but j beat i (W[i][j] > 0).
    """
    n = W.shape[0]
    model = cp_model.CpModel()

    # x[c][s] = 1 if cluster c is assigned score s
    x = [[model.new_bool_var(f"x_{c}_{s}") for s in range(n)] for c in range(n)]

    # Each cluster gets exactly one score
    for c in range(n):
        model.add(sum(x[c][s] for s in range(n)) == 1)

    # Each score assigned to exactly one cluster
    for s in range(n):
        model.add(sum(x[c][s] for c in range(n)) == 1)

    # y[i,j] = 1 if cluster i has a higher score than cluster j
    y = {}
    for i in range(n):
        for j in range(i + 1, n):
            y[i, j] = model.new_bool_var(f"y_{i}_{j}")

    # Link y to x via score ordering
    # score(c) = sum of s * x[c][s]
    for i in range(n):
        for j in range(i + 1, n):
            score_i = sum(s * x[i][s] for s in range(n))
            score_j = sum(s * x[j][s] for s in range(n))
            model.add(score_i - score_j >= 1).only_enforce_if(y[i, j])
            model.add(score_j - score_i >= 1).only_enforce_if(y[i, j].negated())

    # Objective: minimize sum of backward edge weights
    # backward = sum_{i<j} [y[i,j] * W[i][j] + (1 - y[i,j]) * W[j][i]]
    #          = sum_{i<j} [y[i,j] * (W[i][j] - W[j][i])] + constant
    objective_terms = []
    for i in range(n):
        for j in range(i + 1, n):
            coeff = int(W[i][j] - W[j][i])
            if coeff != 0:
                objective_terms.append(coeff * y[i, j])

    constant = sum(int(W[j][i]) for i in range(n) for j in range(i + 1, n))

    if objective_terms:
        model.minimize(sum(objective_terms) + constant)
    else:
        model.minimize(constant)

    solver = cp_model.CpSolver()
    status = solver.solve(model)

    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        matching = {}
        for c in range(n):
            for s in range(n):
                if solver.value(x[c][s]):
                    matching[c] = s
                    break
        return matching
    else:
        return {c: c for c in range(n)}

import itertools
import numpy as np

def brute_force_ranking(W):
    """
    W: n x n numpy array
    return: matching dict {cluster: score}
    """
    n = W.shape[0]
    best_perm = None
    best_cost = float("inf")

    # 枚举所有排列
    for perm in itertools.permutations(range(n)):
        # perm[s] = cluster placed at position s
        # 我们需要 cluster -> score 映射
        score = {cluster: s for s, cluster in enumerate(perm)}

        cost = 0

        # 计算 backward edge cost
        for i in range(n):
            for j in range(i + 1, n):
                if score[i] < score[j]:
                    # i 排在 j 前面
                    cost += W[j][i]
                else:
                    # j 排在 i 前面
                    cost += W[i][j]

        if cost < best_cost:
            best_cost = cost
            best_perm = perm

    # 转成和你原来一样的格式
    matching = {cluster: s for s, cluster in enumerate(best_perm)}
    return matching

def assign_scores_tournament(
    df: pd.DataFrame,
    cluster_col: str,
    scoring_goal: str,
    group_names: list[str],
    labels: list[int],
    model,
    rng,
    n_samples: int = 20,
    sample_size: int = 5,
    true_label_col = None,
):

    print(df[true_label_col].tolist())
    print(labels)
    print(scoring_goal)
    # import pdb
    # pdb.set_trace()

    n_clusters = len(set(labels))
    labels_np = np.asarray(labels)

    # W[j][i] = number of times cluster i was preferred over cluster j
    W = np.zeros((n_clusters, n_clusters))

    messages = []
    pairs = []

    for i in range(n_clusters):
        items_i = df.loc[labels_np == i, cluster_col].tolist()
        for j in range(0, n_clusters):
            if i == j:
                continue

            for it in range(n_samples):
                items_j = df.loc[labels_np == j, cluster_col].tolist()
                
                item_i = rng.choice(items_i, size=sample_size, replace=False)
                item_j = rng.choice(items_j, size=sample_size, replace=False)

                message = compare_clusters_formatter(scoring_goal, item_i, item_j)
                messages.append(message)
                pairs.append((i, j))

    lm_output = model(messages, show_progress_bar=True, logprobs=True)

    for (i, j), raw_output, logp, message in zip(pairs, lm_output.outputs, lm_output.logprobs, messages):
        raw_output = raw_output.strip()
        # print(logp)
        logp = logp[0] if logp else None
        logp = math.exp(float(logp.logprob)) if logp else None
        try:
            winner = int(raw_output)
        except ValueError:
            try:
                parsed = safe_json_loads(raw_output)
                winner = int(parsed) if not isinstance(parsed, list) else int(parsed[0])
            except Exception:
                winner = -1

        print(i, j, winner, logp)

        if winner == 0:
            W[j][i] += logp
            W[i][j] += 1 - logp
        elif winner == 1:
            W[i][j] += logp
            W[j][i] += 1 - logp

        # if W[i][j] and W[j][i]:
        #     print(message)
        #     import pdb
        #     pdb.set_trace()

    # for i in range(n_clusters):
    #     for j in range(i + 1, n_clusters):
    #         if W[i][j] < W[j][i]:
    #             W[i][j], W[j][i] = 0, 1
    #         elif W[i][j] > W[j][i]:
    #             W[i][j], W[j][i] = 1, 0
    #         else:
    #             W[i][j], W[j][i] = 0.5, 0.5

    # matching = assign_scores_ilp(W)
    matching = brute_force_ranking(W)

    for c in range(n_clusters):
        mask = (labels_np == c)
        truths = df.loc[mask, true_label_col].tolist()
        print(f"Cluster: {c} Mathced to: {matching[c]}")
        print(np.bincount(truths))

    with np.printoptions(precision=2, suppress=True):
        print(W)

    labels_out = np.asarray([-1] * len(df))
    for c in range(n_clusters):
        mask = (labels_np == c)
        labels_out[mask] = matching[c]

    return labels_out.tolist(), matching, W