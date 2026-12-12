from typing import Optional

import numpy as np
from numba import njit, prange
from pynndescent import NNDescent
from scipy.sparse import csr_matrix
from scipy.spatial.ckdtree import cKDTree
from sklearn.neighbors import NearestNeighbors


# Minimum index and search width for approximate out-of-sample queries. Recall
# is poor when either is close to 1, even if only one neighbor is needed.
MIN_APPROX_QUERY_WIDTH = 30


@njit(parallel=True, cache=True)
def _sort_rows(indices, data, indptr):
    for i in prange(indptr.shape[0] - 1):
        s, e = indptr[i], indptr[i + 1]
        order = np.argsort(indices[s:e])
        indices[s:e] = indices[s:e][order]
        data[s:e] = data[s:e][order]


def build_knn_graph(
    X: np.ndarray,
    n_neighbors: int,
    metric: str = "euclidean",
    use_approximate_knn: bool = False,
    distance_weights: bool = False,
    query: np.ndarray = None,
    random_state: Optional[int] = None,
    n_jobs: int = -1,
) -> csr_matrix:
    """
    Build a k-nearest-neighbors graph from data.

    Parameters
    ----------
    X : ndarray
        Data matrix of shape (n_samples, n_features).
    n_neighbors : int
        Number of nearest neighbors to use.
    metric : str
        Distance metric to use (e.g., 'euclidean', 'manhattan').
    use_approximate_knn : bool
        If True, use NNDescent for approximate kNN (faster on large datasets).
    distance_weights : bool
        If True, include distances as weights in the returned graph.
    query : np.ndarray
        Data matrix to query for nearest neighbors.
    random_state : int or None
        Random seed for reproducibility.
    n_jobs : int
        Number of parallel workers to use. -1 uses all available workers.

    Returns
    -------
    csr_matrix
        Sparse kNN connectivity or distance graph.
    """
    if query is None:
        query_data = X
    else:
        query_data = query

    n_neighbors = min(n_neighbors, max(X.shape[0] - 1, 0))
    if n_neighbors == 0:
        return csr_matrix((query_data.shape[0], X.shape[0]), dtype=np.float64)

    if use_approximate_knn:
        # Heuristic parameters for NNDescent (from UMAP)
        n_trees = min(64, 5 + int(round((X.shape[0]) ** 0.5 / 20.0)))
        n_iters = max(5, int(round(np.log2(X.shape[0]))))

        if query is None:
            # Each point is returned as its own first neighbor
            width = n_neighbors + 1
        else:
            width = min(max(n_neighbors, MIN_APPROX_QUERY_WIDTH), X.shape[0] - 1)

        nn = NNDescent(
            X,
            n_neighbors=width,
            metric=metric,
            n_trees=n_trees,
            n_iters=n_iters,
            max_candidates=60,
            low_memory=False,
            n_jobs=n_jobs,
            compressed=False,
            random_state=random_state,
        )
        if query is None:
            knn_indices, knn_dists = (a[:, 1:] for a in nn.neighbor_graph)
        else:
            knn_indices, knn_dists = (
                a[:, :n_neighbors] for a in nn.query(query_data, k=width)
            )
        graph = knn_to_csr(knn_dists, knn_indices, distance_weights, n_cols=X.shape[0])
    elif metric != "euclidean":
        nn = NearestNeighbors(
            n_neighbors=n_neighbors + 1, metric=metric, n_jobs=n_jobs
        )
        nn.fit(X)
        knn_dists, knn_indices = nn.kneighbors(query_data)
        if query is None:
            graph = knn_to_csr(
                knn_dists[:, 1:],
                knn_indices[:, 1:],
                distance_weights,
                n_cols=X.shape[0],
            )
        else:
            graph = knn_to_csr(
                knn_dists[:, :-1],
                knn_indices[:, :-1],
                distance_weights,
                n_cols=X.shape[0],
            )
    else:
        tree = cKDTree(X)
        knn_dists, knn_indices = tree.query(
            query_data, k=n_neighbors + 1, workers=n_jobs
        )
        if query is None:
            graph = knn_to_csr(
                knn_dists[:, 1:],
                knn_indices[:, 1:],
                distance_weights,
                n_cols=X.shape[0],
            )
        else:
            graph = knn_to_csr(
                knn_dists[:, :-1],
                knn_indices[:, :-1],
                distance_weights,
                n_cols=X.shape[0],
            )

    return graph


def knn_to_csr(
    knn_dists: np.ndarray,
    knn_indices: np.ndarray,
    distance_weights: bool = False,
    n_cols: int = None,
) -> csr_matrix:
    """
    Convert KNN indices and distances to CSR matrix format.

    Parameters
    ----------
    knn_dists : ndarray
        Array of neighbor distances with shape (n_samples, k).
    knn_indices : ndarray
        Array of neighbor indices with shape (n_samples, k).
    distance_weights : bool
        If True use distances as weights, otherwise use 1.0 for each edge.
    n_cols : int
        Number of columns, equal to number of rows in KNN training data.

    Returns
    -------
    csr_matrix
        Sparse kNN matrix of shape (n_samples, n_cols).
    """
    n_samples, k = knn_indices.shape
    if n_cols is None:
        n_cols = n_samples

    nnz = n_samples * k
    idx_dtype = np.int32 if max(nnz, n_cols) < 2**31 else np.int64

    indices = np.ascontiguousarray(knn_indices, dtype=idx_dtype).ravel()

    if nnz and (indices.min() < 0 or indices.max() >= n_cols):
        raise ValueError("knn_indices contain out-of-range column indices")

    indptr = np.arange(0, nnz + 1, k, dtype=idx_dtype)
    if distance_weights:
        data = np.ascontiguousarray(knn_dists, dtype=np.float64).ravel()
    else:
        data = np.ones(nnz, dtype=np.float64)

    A = csr_matrix((data, indices, indptr), shape=(n_samples, n_cols))
    _sort_rows(A.indices, A.data, A.indptr)
    A.has_sorted_indices = True
    A.sum_duplicates()
    return A
