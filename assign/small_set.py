import numpy as np

from lotus.settings import settings

from utils.utils import cosine_sim

def assign_from_small_set_labels(small_set, labels_small_set, batch, labels, n_clusters):
    idx_small = small_set.index
    idx_small_map = {v:i for i,v in enumerate(idx_small)}

    n1, n2 = len(small_set), len(batch)

    print(f"n2 = {n2}")

    idx_batch = batch.index
    idx_batch_map = {v:i for i,v in enumerate(idx_batch)}

    coappear = np.zeros((n1, n2), dtype=float)
    cooccur = np.zeros((n1, n2), dtype=float)

    for (i, j, val) in labels:
        ii = idx_small_map[i]
        jj = idx_batch_map[j]
        cooccur[ii, jj] += 1
        coappear[ii, jj] += val

    batch_assignment = []

    for j in range(n2):
        dist_clusters = np.zeros(n_clusters, dtype=float)
        cnt_clusters = np.zeros(n_clusters, dtype=int)
        val_clusters = np.zeros(n_clusters, dtype=int)

        for i in range(n1):
            if cooccur[i, j] > 0:
                c = labels_small_set[i]
                # print(labels_small_set[i], coappear[i, j], coappear[i, j] / cooccur[i, j])
                dist_clusters[c] += 1 - coappear[i, j] / cooccur[i, j]
                cnt_clusters[c] += 1

        val_clusters = np.array([2 * dist_clusters[c] - cnt_clusters[c] for c in range(n_clusters)])
        batch_assignment.append(val_clusters.argmin())
        print(val_clusters.argmin())
    return batch_assignment
    
def assign_from_small_set_embeddings(small_set, labels_small_set, rest_set, n_clusters, cluster_col, threshold, true_label_col):
    n1 = len(small_set)
    n2 = len(rest_set)

    rm = settings.rm
    vs = settings.vs
    if rm is None or vs is None:
        raise ValueError(
            "The retrieval model must be an instance of RM, and the vector store must be an instance of VS."
        )

    emb_small = rm(small_set[cluster_col].tolist())
    emb_rest = rm(rest_set[cluster_col].tolist())

    assignment = []

    for i in range(n2):
        xi = emb_rest[i]
        dist_clusters = np.zeros(n_clusters)
        cnt_clusters = np.zeros(n_clusters)
        for j in range(n1):
            yj = emb_small[j]
            c = labels_small_set[j]
            dist_clusters[c] += 1 - cosine_sim(xi, yj)
            cnt_clusters[c] += 1
        val_clusters = dist_clusters / cnt_clusters
        # val_clusters = 2 * dist_clusters - cnt_clusters
        print(val_clusters)
        print(cnt_clusters)
        sorted_vals = np.sort(val_clusters)
        gap = sorted_vals[1] - sorted_vals[0]
        if gap > threshold:
            cur_label = val_clusters.argmin()
        else:
            cur_label = -1
        print(cur_label, gap, rest_set.iloc[i][true_label_col])
        assignment.append(cur_label)
    
    return assignment