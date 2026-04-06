import numpy as np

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