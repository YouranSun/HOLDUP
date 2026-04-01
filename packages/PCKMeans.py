import math
import numpy as np
from ortools.linear_solver import pywraplp
import random
import scipy.spatial.distance
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.preprocessing import normalize
from sklearn.utils import check_random_state
from sklearn.utils.extmath import row_norms
from tqdm import tqdm

import time

from sklearn.preprocessing import normalize
from sklearn.utils.extmath import row_norms

class ClusteringNotFoundException(Exception):
    pass

class EmptyClustersException(Exception):
    pass

class InconsistentConstraintsException(Exception):
    pass

class KMeans:
    def __init__(self, n_clusters=3, max_iter=100, num_reinit=1, normalize_vectors=False, split_normalization=False, init="random", split_point=300, verbose=False, seed=None):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.normalize_vectors = normalize_vectors
        self.split_normalization = split_normalization
        assert init in ["random", "k-means++"]
        self.init = init
        self.verbose = verbose
        self.num_reinit = num_reinit
        self.split_point = split_point

        self.seed = seed
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        self.random_state = check_random_state(seed)

    def fit(self, X, y=None, **kwargs):
        # Initialize cluster centers

        X_mean = X.mean(axis=0)
        X -= X_mean
    
        min_inertia = np.inf
        for random_seed in range(self.num_reinit):
            start = time.perf_counter()
            original_start = start
            cluster_centers = self._init_cluster_centers(X, y, random_seed=random_seed)
            elapsed = time.perf_counter() - start
            if self.verbose:
                print(f"{self.init} k-means initialization took {round(elapsed, 4)} seconds.")

            # Repeat until convergence
            cluster_centers_shift = np.zeros(cluster_centers.shape)

            for iteration in range(self.max_iter):
                print(f"iteration {iteration}")
                timer_dict = {}
                timer = time.perf_counter()
                if self.normalize_vectors:
                    if self.split_normalization:
                        kg_centers = normalize(cluster_centers[:, :self.split_point], axis=1, norm="l2")
                        bert_centers = normalize(cluster_centers[:, self.split_point:], axis=1, norm="l2")
                        cluster_centers = np.hstack([kg_centers, bert_centers])
                    else:
                        cluster_centers = normalize(cluster_centers, axis=1, norm="l2")
                    timer_dict["Centroid normalization"] = round(time.perf_counter() - timer, 3)
                    timer = time.perf_counter()

                prev_cluster_centers = cluster_centers.copy()
                prev_cluster_centers_shift = cluster_centers_shift.copy()
                timer_dict["Copy Centroids"] = round(time.perf_counter() - timer, 3)
                timer = time.perf_counter()

                # Assign clusters
                labels = self._assign_clusters(X, y, cluster_centers, self._dist).copy()
                timer_dict["Assign clusters"] = round(time.perf_counter() - timer, 3)
                timer = time.perf_counter()

                # Estimate means
                cluster_centers = self._get_cluster_centers(X, labels).copy()
                timer_dict["Estimate cluster centers"] = round(time.perf_counter() - timer, 3)
                timer = time.perf_counter()

                # Check for convergence
                cluster_centers_shift = (prev_cluster_centers - cluster_centers)
                converged = np.allclose(cluster_centers_shift, np.zeros(cluster_centers.shape), atol=1e-6, rtol=0)
                timer_dict["Check convergence"] = round(time.perf_counter() - timer, 3)
                timer = time.perf_counter()
                print(f"K-Means iteration {iteration} took {round(time.perf_counter() - original_start, 3)} seconds.")

                print(f"Timer dict: {timer_dict}")

                if converged: break

            inertia = 0
            for row_idx in range(len(X)):
                assigned_cluster_center = cluster_centers[labels[row_idx]]
                inertia += scipy.spatial.distance.euclidean(X[row_idx], assigned_cluster_center)

            if inertia <= min_inertia:
                min_inertia = inertia
                self.cluster_centers_, self.labels_ = cluster_centers, labels
                self.inertia = inertia

        return self

    def _init_cluster_centers(self, X, y=None, seed_set = None, duplicate_eps = 1e-8, random_seed=0):
        random_state = np.random.RandomState(random_seed)
        assert self.n_clusters <= len(X), breakpoint()
        x_squared_norms = row_norms(X, squared=True)

        if self.init == "random":
            remaining_row_idxs = list(range(len(X)))
            seeds = np.empty((self.n_clusters, X.shape[1]))
            seeds[:] = np.nan
            for i in range(self.n_clusters):
                while True:
                    sampled_idx = random.choice(remaining_row_idxs)
                    sampled_vector = X[sampled_idx]
                    distance_to_seeds = np.linalg.norm(seeds - sampled_vector, axis=1)
                    unique = False
                    if i == 0:
                        unique = True
                    else:
                        duplicate_found = np.min(distance_to_seeds[np.logical_not(np.isnan(distance_to_seeds))]) < duplicate_eps
                        if not duplicate_found:
                            unique = True
                    remaining_row_idxs.remove(sampled_idx)
                    if unique:
                        seeds[i] = sampled_vector
                        break
        else:
            timer_dict = {}
            timer = time.perf_counter()
            kpp_start = timer

            # Use k-means++ (https://en.wikipedia.org/wiki/K-means%2B%2B#Improved_initialization_algorithm) to 
            # initialize the cluster centers.

            # Using the same method as described by Arthur and Vassilvitskii (2007), we choose `n_local_trials`
            # top candidates for the next cluster center and select the one among these which will most reduce
            # the sum total distance to the existing set of cluster centers.
            n_local_trials = 2 + int(np.log(self.n_clusters))

            # This is an expensive >quadratic operation which will be very slow for large datasets.
            cluster_seeds = []
            remaining_row_idxs = list(range(len(X)))
            if seed_set is None:
                # Pick initial cluster center.
                sampled_idx = random_state.choice(remaining_row_idxs)
                seed_set = [X[sampled_idx]]
                cluster_seeds.append(X[sampled_idx])
            else:
                cluster_seeds.extend(seed_set)

            closest_dist_sq_all = euclidean_distances(seed_set, X, Y_norm_squared=x_squared_norms, squared=True)
            timer_dict["Initial Euclidean Distances"] = time.perf_counter() - timer
            timer = time.perf_counter()

            timer_dict["Pairwise Euclidean Distances"] = 0
            timer_dict["Compute candidate potentials"] = 0
            closest_dist_sq = np.min(closest_dist_sq_all, axis=0)
            for i in tqdm(range(len(cluster_seeds), self.n_clusters)):
                nearest_distances_normalized = closest_dist_sq / sum(closest_dist_sq)
                assert len(nearest_distances_normalized.shape) == 1
                assert len(remaining_row_idxs) == len(nearest_distances_normalized)

                # Try out the top 'n_local_trials' choices for the next seed, and choose the one with least
                # average distance to other points in the dataset.
                candidate_ids = random_state.choice(remaining_row_idxs, p=nearest_distances_normalized, size=n_local_trials)
                start = time.perf_counter()
                distance_to_candidates = euclidean_distances(X[candidate_ids], X, Y_norm_squared=x_squared_norms, squared=True)
                timer_dict["Pairwise Euclidean Distances"] += time.perf_counter() - start

                start = time.perf_counter()
                min_remaining_distance_to_candidates = np.minimum(closest_dist_sq, distance_to_candidates)
                candidate_potentials = min_remaining_distance_to_candidates.sum(axis=1)
                best_candidate = np.argmin(candidate_potentials)
                timer_dict["Compute candidate potentials"] += time.perf_counter() - start

                # The `closest_dist_sq` array should contain the distance from each point in
                # the dataset to its closest seed point.
                closest_dist_sq = min_remaining_distance_to_candidates[best_candidate]
                cluster_seeds.append(X[candidate_ids[best_candidate]])
            seeds = np.vstack(cluster_seeds)
            timer_dict["Total K-Means++ time"] = time.perf_counter() - kpp_start
            print(f"Total K-Means++ times: {timer_dict}")
        return seeds

    def _dist(self, x, y):
        return np.sqrt(np.sum((x - y) ** 2))

    def _assign_clusters(self, X, y, cluster_centers, dist):
        labels = np.full(X.shape[0], fill_value=-1)

        start = time.perf_counter()

        point_cluster_distances = euclidean_distances(X, cluster_centers, squared=False)
        labels = np.argmin(point_cluster_distances, axis=1)
        # for i, x in enumerate(X):
        #    labels[i] = np.argmin([dist(x, c) for c in cluster_centers])

        end = time.perf_counter()
        print(f"Assigning points to clusters took {round(end - start, 3)} seconds.")

        start = time.perf_counter()
        # Handle empty clusters
        # See https://github.com/scikit-learn/scikit-learn/blob/0.19.1/sklearn/cluster/_k_means.pyx#L309
        n_samples_in_cluster = np.bincount(labels, minlength=self.n_clusters)
        empty_clusters = np.where(n_samples_in_cluster == 0)[0]

        if len(empty_clusters) > 0:
            raise EmptyClustersException

        end = time.perf_counter()
        print(f"Handling empty clusters took {round(end - start, 3)} seconds.")

        return labels

    def _get_cluster_centers(self, X, labels):
        start = time.perf_counter()
        cluster_centers = np.array([X[labels == i].mean(axis=0) for i in range(self.n_clusters)])
        end = time.perf_counter()
        print(f"Computing cluster centers took {round(end - start, 3)} seconds.")
        return cluster_centers

def preprocess_constraints_no_transitive_closure(ml, cl, n):
    "Create a graph of constraints for both must- and cannot-links"

    # Represent the graphs using adjacency-lists
    ml_graph, cl_graph = {}, {}
    for i in range(n):
        ml_graph[i] = set()
        cl_graph[i] = set()

    def add_both(d, i, j):
        d[i].add(j)
        d[j].add(i)

    for (i, j) in ml:
        ml_graph[i].add(j)
        ml_graph[j].add(i)

    for (i, j) in cl:
        cl_graph[i].add(j)
        cl_graph[j].add(i)

    return ml_graph, cl_graph

class PCKMeans(KMeans):
    def __init__(self, n_clusters=3, max_iter=100, w=10, init="random", normalize_vectors=False, split_normalization=False, side_information=None, seed=None):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.w = w
        self.init = init
        self.normalize_vectors = normalize_vectors
        self.split_normalization = split_normalization
        self.side_information = side_information
        self.seed = seed
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        self.random_state = check_random_state(seed)

    def fit(self, X, y=None, ml=[], cl=[], prev_labels=None):
        # Preprocess constraints
        # _, _, neighborhoods = preprocess_constraints(ml, cl, X.shape[0])
        ml_graph, cl_graph = preprocess_constraints_no_transitive_closure(ml, cl, X.shape[0])

        # print(f"ML constraints:\n{ml}\n")
        # print(f"CL constraints:\n{cl}\n")

        # print(f"Num neighborhoods: {sorted([len(n) for n in neighborhoods])}\n\n\n")

        # Initialize centroids
        start = time.perf_counter()
        cluster_centers = self._initialize_cluster_centers(X, prev_labels=prev_labels)
        # cluster_centers = self._initialize_cluster_centers(X, neighborhoods)
        elapsed = time.perf_counter() - start
        print(f"Initializing neighborhoods took {round(elapsed, 4)} seconds")


        # Repeat until convergence
        for iteration in range(self.max_iter):
            # print(f"\n\n\n\niteration: {iteration}")


            if self.normalize_vectors:
                if self.split_normalization:
                    kg_centers = normalize(cluster_centers[:, :300], axis=1, norm="l2")
                    bert_centers = normalize(cluster_centers[:, 300:], axis=1, norm="l2")
                    cluster_centers = np.hstack([kg_centers, bert_centers])
                else:
                    cluster_centers = normalize(cluster_centers, axis=1, norm="l2")

            start = time.perf_counter()
            # Assign clusters
            labels = self._assign_clusters(X, cluster_centers, ml_graph, cl_graph, self.w)

            # Estimate means
            prev_cluster_centers = cluster_centers
            cluster_centers = self._get_cluster_centers(X, labels)

            # Check for convergence
            difference = (prev_cluster_centers - cluster_centers)
            converged = np.allclose(difference, np.zeros(cluster_centers.shape), atol=1e-6, rtol=0)
            elapsed = time.perf_counter() - start
            # print(f"elapsed time: {round(elapsed, 3)}")

            # if self.side_information is not None and not isinstance(self.side_information, list) and iteration % 10 == 0:
            #     ave_prec, ave_recall, ave_f1, macro_prec, micro_prec, pair_prec, macro_recall, micro_recall, pair_recall, macro_f1, micro_f1, pairwise_f1, model_clusters, model_Singletons, gold_clusters, gold_Singletons  = cluster_test(self.side_information.p, self.side_information.side_info, labels, self.side_information.true_ent2clust, self.side_information.true_clust2ent)
            #     metric_dict = {"macro_f1": macro_f1, "micro_f1": micro_f1, "pairwise_f1": pairwise_f1, "ave_f1": ave_f1}
            #     print(f"metric_dict at iteration {iteration}:\t{metric_dict}")

            if converged: break

        self.cluster_centers_, self.labels_ = cluster_centers, labels

        return self

    def _initialize_cluster_centers(self, X, neighborhoods=None, prev_labels=None):
        if self.init == "prev_labels" and prev_labels is not None:
            print("Initializing cluster centers from previous labels (warm start).")
            cluster_centers = self._get_cluster_centers(X, prev_labels)
            return cluster_centers
        else:
            return super()._init_cluster_centers(X)
        
        neighborhood_centers = np.array([X[neighborhood].mean(axis=0) for neighborhood in neighborhoods])
        neighborhood_sizes = np.array([len(neighborhood) for neighborhood in neighborhoods])

        print("Initializing cluster centers")
        if len(neighborhoods) > self.n_clusters:
            # Select K largest neighborhoods' centroids
            cluster_centers = neighborhood_centers[np.argsort(neighborhood_sizes)[-self.n_clusters:]]
        else:
            if len(neighborhoods) > 0:
                cluster_centers = neighborhood_centers
            else:
                cluster_centers = np.empty((0, X.shape[1]))

            # FIXME look for a point that is connected by cannot-links to every neighborhood set

            if len(neighborhoods) < self.n_clusters:
                if self.init == "k-means++":
                    print("Running K-Means++")
                    if len(list(cluster_centers)) > 0:
                        cluster_centers = super()._init_cluster_centers(X, seed_set=list(cluster_centers))
                    else:
                        cluster_centers = super()._init_cluster_centers(X)
                else:
                    remaining_cluster_centers = X[np.random.choice(X.shape[0], self.n_clusters - len(neighborhoods), replace=False), :]
                    cluster_centers = np.concatenate([cluster_centers, remaining_cluster_centers])
        return cluster_centers

    def _objective_function(self, x_i, point_cluster_distances, c_i, labels, ml_graph, cl_graph, w, print_terms=False):
        distance = 1 / 2 * point_cluster_distances[x_i, c_i]

        ml_penalty = 1
        for y_i in ml_graph[x_i]:
            if labels[y_i] != -1 and labels[y_i] != c_i:
                # ml_penalty += (max_pairwise_distance - distance)/2
                # assert max_pairwise_distance - distance >= -1e-10
                ml_penalty += w
#                ml_penalty += distance

        cl_penalty = 1
        for y_i in cl_graph[x_i]:
            if labels[y_i] == c_i:
                # cl_penalty += distance
                cl_penalty += w
#                 cl_penalty += distance

        if print_terms:
            metric_dict = {"x_i": x_i, "distance": round(distance, 4), "ml_penalty": round(ml_penalty, 4), "cl_penalty": round(ml_penalty, 4)}
            # print(json.dumps(metric_dict))

        return distance + ml_penalty + cl_penalty, ml_penalty, cl_penalty

    def _assign_clusters(self, X, cluster_centers, ml_graph, cl_graph, w):
        labels = np.full(X.shape[0], fill_value=-1)
        min_cluster_distances = []

        index = list(range(X.shape[0]))
        point_cluster_distances = euclidean_distances(X, cluster_centers, squared=True)
        np.random.shuffle(index)

        for x_i in index:
            cluster_distances = [self._objective_function(x_i, point_cluster_distances, c_i, labels, ml_graph, cl_graph, w)[0] for c_i in range(self.n_clusters)]
            min_cluster_distances.append(min(cluster_distances))
            labels[x_i] = np.argmin(cluster_distances)

        # Handle empty clusters
        # See https://github.com/scikit-learn/scikit-learn/blob/0.19.1/sklearn/cluster/_k_means.pyx#L309
        n_samples_in_cluster = np.bincount(labels, minlength=self.n_clusters)
        empty_clusters = np.where(n_samples_in_cluster == 0)[0]

        continue_counter = 0
        while len(empty_clusters) > 0:
            original_labels = labels.copy()
            # print(f"Empty clusters: {empty_clusters}")
            points_by_min_cluster_distance = np.argsort(-np.array(min_cluster_distances))
            i = 0
            for cluster_idx in list(empty_clusters):
                while n_samples_in_cluster[labels[points_by_min_cluster_distance[i]]] == 1:
                    i += 1
                labels[points_by_min_cluster_distance[i]] = cluster_idx
                i += 1

            n_samples_in_cluster = np.bincount(labels, minlength=self.n_clusters)
            empty_clusters = np.where(n_samples_in_cluster == 0)[0]
            if len(empty_clusters) > 0:
                continue_counter += 1
            if continue_counter > 10:
                breakpoint()
        return labels

    def _get_cluster_centers(self, X, labels):
        return np.array([X[labels == i].mean(axis=0) for i in range(self.n_clusters)])