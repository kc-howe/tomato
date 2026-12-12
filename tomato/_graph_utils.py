from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Optional

import numpy as np
import scipy.sparse as sp
from numba import njit
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree, connected_components
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from tomato._union_find import find, UnionFind
from tomato.metric import SCIPY_METRIC_NAMES


def first_entry_per_row(A, fill=-1):
    """
    Column of the first stored entry in each CSR row, plus a mask of non-empty rows.
    """
    has = np.diff(A.indptr) > 0
    out = np.full(A.shape[0], fill, dtype=np.int64)
    out[has] = A.indices[A.indptr[:-1][has]]
    return out, has


@njit(cache=True)
def get_connected_components(indptr, indices, mask):
    """
    Return comp_id array (len n) where nodes not in mask have -1,
    and comp_id >= 0 for nodes in mask. Also returns n_components.
    """
    n = mask.shape[0]
    comp_id = -1 * np.ones(n, dtype=np.int64)
    stack = np.empty(n, dtype=np.int64)
    comp = 0
    for i in range(n):
        if not mask[i] or comp_id[i] != -1:
            continue
        top = 0
        stack[top] = i
        top += 1
        comp_id[i] = comp
        while top > 0:
            top -= 1
            node = stack[top]
            start = indptr[node]
            end = indptr[node + 1]
            for ptr in range(start, end):
                nbr = indices[ptr]
                if mask[nbr] and comp_id[nbr] == -1:
                    comp_id[nbr] = comp
                    stack[top] = nbr
                    top += 1
        comp += 1
    return comp_id, comp


@njit
def get_assignment_parents(parent, basin_assignment):
    """
    For each entry in `basin_assignment` return the root parent using
    path compression on `parent`. Negative assignments (e.g. noise) are preserved.
    Both arrays must be integer numpy arrays.
    """
    n = basin_assignment.shape[0]
    out = np.empty(n, dtype=parent.dtype)
    psize = parent.shape[0]
    for i in range(n):
        r = basin_assignment[i]

        if r < 0 or r >= psize:
            out[i] = r
            continue

        root = r
        while parent[root] != root:
            parent[root] = parent[parent[root]]
            root = parent[root]
        out[i] = root
    return out


def _best_edge_per_row(A, mask, key, ascending):
    """
    A    : CSR matrix.
    mask : bool per stored edge (which edges are candidates).
    key  : per-edge value to maximise (ascending) or minimise (descending).
    Keeps, per row, the FIRST candidate edge with the extreme key
    (same tie-break as groupby().idxmax/idxmin on CSR-ordered COO).
    """
    indptr, indices, data = A.indptr, A.indices, A.data
    n = A.shape[0]

    e = np.flatnonzero(mask)
    if e.size == 0:
        return csr_matrix(A.shape, dtype=data.dtype)

    rows = np.repeat(np.arange(n, dtype=np.int32), np.diff(indptr))[e]
    k = key[e]

    starts = np.flatnonzero(np.r_[True, rows[1:] != rows[:-1]])
    seg_len = np.diff(np.r_[starts, k.size])
    reducer = np.maximum if ascending else np.minimum
    is_best = k == np.repeat(reducer.reduceat(k, starts), seg_len)

    pos = np.flatnonzero(is_best)
    seg_of = np.repeat(np.arange(starts.size), seg_len)[pos]
    first = pos[np.r_[True, seg_of[1:] != seg_of[:-1]]]

    best_e, best_rows = e[first], rows[first]
    out_indptr = np.zeros(n + 1, dtype=indptr.dtype)
    np.cumsum(np.bincount(best_rows, minlength=n), out=out_indptr[1:])
    return csr_matrix((data[best_e], indices[best_e], out_indptr), shape=A.shape)


def compute_gradients(adjacency, f, ascending=True, use_edge_gradients=False):
    A = adjacency.tocsr()
    f_col = f[A.indices]
    f_row = np.repeat(f, np.diff(A.indptr))
    mask = (f_col > f_row) if ascending else (f_col < f_row)
    del f_row
    key = A.data if use_edge_gradients else f_col
    return _best_edge_per_row(A, mask, key, ascending)


def compute_incidence_gradients(
    adjacency, f_train, f_test, ascending=True, use_edge_gradients=False
):
    A = adjacency.tocsr()
    f_col = f_train[A.indices]
    f_row = np.repeat(f_test, np.diff(A.indptr))
    mask = (f_col > f_row) if ascending else (f_col < f_row)
    del f_row
    key = A.data if use_edge_gradients else f_col
    return _best_edge_per_row(A, mask, key, ascending)


def compute_saddles(adjacency, f, basin_assignment, ascending=True):
    A = adjacency.tocsr()
    n = A.shape[0]
    indptr, cols = A.indptr, A.indices
    counts = np.diff(indptr)

    ba = np.asarray(basin_assignment)
    B = int(ba.max()) + 1
    ba32 = ba.astype(np.int32 if B < 2**31 else np.int64, copy=False)

    ru = np.repeat(ba32, counts)
    rv = ba32[cols]
    e = np.flatnonzero(ru != rv)
    if e.size == 0:
        return {}

    ru, rv, cols_m = ru[e], rv[e], cols[e]
    rows_m = np.repeat(np.arange(n, dtype=np.int32), np.diff(indptr))[e]
    f_u, f_v = f[rows_m], f[cols_m]
    h = np.minimum(f_u, f_v) if ascending else np.maximum(f_u, f_v)

    lo = np.minimum(ru, rv).astype(np.int64)
    hi = np.maximum(ru, rv).astype(np.int64)
    key = lo * B + hi

    order = np.argsort(key, kind="stable")
    ks, hs = key[order], h[order]
    starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
    reducer = np.maximum if ascending else np.minimum
    vals = reducer.reduceat(hs, starts)
    uk = ks[starts]

    return dict(zip(zip((uk // B).tolist(), (uk % B).tolist()), vals.tolist()))


def _saddles_to_csr(saddles) -> csr_matrix:
    """
    Convert `saddles` dictionary to a symmetric undirected sparse graph.

    Parameters
    ----------
    saddles : dict
        Dictionary mapping (node1, node2) -> weight (float).

    Returns
    -------
    csr_matrix
        Symmetric sparse adjacency matrix of shape (n_nodes, n_nodes),
        where n_nodes is the largest node index + 1.
    """
    if not saddles:
        return csr_matrix((0, 0))

    rows, cols, data = zip(*[(u, v, w) for (u, v), w in saddles.items()])
    rows = np.array(rows, dtype=np.int32)
    cols = np.array(cols, dtype=np.int32)
    data = np.array(data, dtype=np.float64)

    n_nodes = cols.max() + 1

    rows_sym = np.concatenate([rows, cols])
    cols_sym = np.concatenate([cols, rows])
    data_sym = np.concatenate([data, data])

    mat = csr_matrix((data_sym, (rows_sym, cols_sym)), shape=(n_nodes, n_nodes))
    mat.sort_indices()

    return mat


def build_merge_tree(critical_points, basin_assignment, f, saddles, ascending=True):
    """
    Construct the final merge tree from condensed graph edges.

    Parameters
    ----------
    critical_points : ndarray
        Indices of critical points
    basin_assignment : ndarray
        Basin assignment of each node to critical point
    f : ndarray
        Function values per node
    saddles : dict
        Mapping of (cp1, cp2) to saddle height
    ascending : bool, default=True
        If True, merge tree for ascending case; else descending

    Returns
    -------
    saddle : csr_matrix
        Symmetric saddle matrix
    mst : csr_matrix
        Minimum spanning tree of saddles
    merge_tree : list
        List of merge tuples (dead, survivor, h, merged_size)
    death : dict
        Mapping of critical point to death value (saddle height)
    cluster_size_map : dict
        Final cluster sizes after all merges
    attachment : dict
        Mapping of each dead critical point to the basin it meets at its saddle.
        Unlike the survivor, which is the root of the full merge tree, this is
        the basin on the other side of the saddle edge.
    """

    saddle = _saddles_to_csr(saddles)
    if ascending:
        saddle_sym = saddle.maximum(saddle.T)
        saddle_sym.data = -saddle_sym.data
        saddle = saddle_sym

    mst = minimum_spanning_tree(saddle)

    if ascending:
        mst.data = -mst.data

    parent = {r: r for r in critical_points}

    merge_tree = []
    death = dict()
    attachment = dict()

    mst_coo = mst.tocoo()
    order = np.argsort(-mst_coo.data if ascending else mst_coo.data, kind="stable")
    edges = list(
        zip(
            mst_coo.row[order].tolist(),
            mst_coo.col[order].tolist(),
            mst_coo.data[order].tolist(),
        )
    )

    counts = np.bincount(basin_assignment)
    nz = np.flatnonzero(counts)
    cluster_size_map = dict(zip(nz.tolist(), counts[nz].tolist()))

    birth = {r: f[r] for r in critical_points}

    for r1, r2, h in edges:
        r1_basin = find(r1, parent)
        r2_basin = find(r2, parent)
        if r1_basin == r2_basin:
            continue

        if ascending:
            if birth[r1_basin] >= birth[r2_basin]:
                survivor, dead = r1_basin, r2_basin
            else:
                survivor, dead = r2_basin, r1_basin
            birth[survivor] = max(birth[survivor], birth[dead])
        else:
            if birth[r1_basin] <= birth[r2_basin]:
                survivor, dead = r1_basin, r2_basin
            else:
                survivor, dead = r2_basin, r1_basin
            birth[survivor] = min(birth[survivor], birth[dead])

        dead_size = cluster_size_map[dead]
        survivor_size = cluster_size_map[survivor]
        merged_size = dead_size + survivor_size

        cluster_size_map[survivor] = merged_size
        del cluster_size_map[dead]

        parent[dead] = survivor
        death[dead] = h
        attachment[dead] = r2 if dead == r1_basin else r1
        merge_tree.append((dead, survivor, h, merged_size))

    return saddle, mst, merge_tree, death, cluster_size_map, attachment


def compute_persistence(f, death, critical_points, ascending=True):
    """
    Compute a persistence diagram from critical_point degrees and persistence.

    Parameters
    ----------
    f : ndarray
        Function values per node
    death : dict
        Mapping of critical point to death value (saddle height)
    critical_points : ndarray
        Indices of critical points
    ascending : bool, default=True
        If True, compute persistence for ascending case; else descending

    Returns
    -------
    persistence : dict
        Mapping of critical point to persistence value
    diagram : ndarray
        Persistence diagram, shape (n_critical, 2)
    persistences : ndarray
        Persistence values array
    cluster_sizes : ndarray
        Cluster sizes at each critical point
    weighted_persistences : ndarray
        Persistence weighted by cluster size
    """

    birth = f[critical_points]

    # Modes that never merge die at the far end of the range of f
    if ascending:
        default_death = f.min()
        death_vals = np.array(
            [death.get(r, default_death) for r in critical_points], dtype=np.float64
        )
        persistence_values = birth - death_vals
        persistence_values = np.maximum(persistence_values, 0.0)
        diagram = np.column_stack([death_vals, birth])
    else:
        default_death = f.max()
        death_vals = np.array(
            [death.get(r, default_death) for r in critical_points], dtype=np.float64
        )
        persistence_values = death_vals - birth
        persistence_values = np.maximum(persistence_values, 0.0)
        death = birth + persistence_values
        diagram = np.column_stack([birth, death])

    persistence = dict(zip(critical_points, persistence_values))

    lifetimes = diagram[:, 1] - diagram[:, 0]

    return persistence, diagram, lifetimes


def compute_stabilities(
    f, death, critical_points, merge_tree, basin_assignment, ascending=True
):
    """
    Compute cluster stability (persistence weighted by cluster size).

    Parameters
    ----------
    f : ndarray
        Function values per node
    death : dict
        Mapping of critical point to death value (saddle height)
    critical_points : ndarray
        Indices of critical points
    merge_tree : list
        List of merge tuples (dead, survivor, h, merged_size)
    basin_assignment : ndarray
        Basin assignment of each node to critical point
    ascending : bool, default=True
        If True, compute persistence for ascending case; else descending

    Returns
    -------
    (persistence, diagram, stabilities)
    """

    persistence, diagram, lifetimes = compute_persistence(
        f, death, critical_points, ascending
    )

    unique_basins, counts = np.unique(basin_assignment, return_counts=True)
    sizes = dict(zip(unique_basins.tolist(), counts.tolist()))
    size_at_death = {}
    for dead, survivor, _, merged_size in merge_tree:
        size_at_death[dead] = sizes[dead]
        sizes[survivor] = merged_size

    cluster_sizes = np.array(
        [size_at_death.get(cp, sizes.get(cp, 0)) for cp in critical_points],
        dtype=int,
    )

    normalized_sizes = cluster_sizes / cluster_sizes.max()
    stabilities = normalized_sizes * lifetimes
    diagram = normalized_sizes[:, None] * diagram
    persistence = {
        cp: normalized_sizes[i] * pv for i, (cp, pv) in enumerate(persistence.items())
    }

    return persistence, diagram, stabilities


def _find_bridge_nodes(
    c1: int,
    c2: int,
    pos: np.ndarray,
    graph: csr_matrix,
    metric: str,
) -> tuple[int, int]:
    """
    Hill-climb from both sides until neither endpoint can move closer
    to the other along graph edges.

    Parameters
    ----------
    c1, c2 : int
        Seed nodes in two different components.
    pos : np.ndarray
        Node positions, shape (n, d).
    graph : csr_matrix
        Adjacency matrix of the graph.
    metric : str
        Any distance metric accepted by `scipy.spatial.distance.cdist`
        (e.g. "euclidean", "cosine", "minkowski").

    Returns
    -------
    (c1, c2) : tuple[int, int]
        Locally optimal bridge node pair.
    """
    while True:
        moved = False

        # Try to advance c1 toward c2
        nbrs1 = graph.indices[graph.indptr[c1] : graph.indptr[c1 + 1]]
        if len(nbrs1):
            dists = cdist(pos[nbrs1], pos[[c2]], metric=metric).ravel()
            best_n1 = nbrs1[dists.argmin()]
            if dists.min() < cdist(pos[[c1]], pos[[c2]], metric=metric).item():
                c1 = best_n1
                moved = True

        # Try to advance c2 toward c1
        nbrs2 = graph.indices[graph.indptr[c2] : graph.indptr[c2 + 1]]
        if len(nbrs2):
            dists = cdist(pos[nbrs2], pos[[c1]], metric=metric).ravel()
            best_n2 = nbrs2[dists.argmin()]
            if dists.min() < cdist(pos[[c2]], pos[[c1]], metric=metric).item():
                c2 = best_n2
                moved = True

        if not moved:
            break

    return c1, c2


def _find_best_bridge(
    nodes_a: np.ndarray,
    nodes_b: np.ndarray,
    pos: np.ndarray,
    graph: csr_matrix,
    n_seeds: int,
    metric: str,
    rng: np.random.Generator,
) -> tuple[int, int, float]:
    """
    Run hill-climb from multiple random seed pairs between two components,
    returning the bridge with the smallest final distance.

    Parameters
    ----------
    nodes_a, nodes_b : np.ndarray
        Node indices belonging to each component.
    pos : np.ndarray
        Node positions, shape (n, d).
    graph : csr_matrix
        Adjacency matrix of the graph.
    n_seeds : int
        Number of random seed pairs to try.
    metric : str
        Any distance metric accepted by `scipy.spatial.distance.cdist`
        (e.g. "euclidean", "cosine", "minkowski").
    rng : np.random.Generator
        Random number generator.

    Returns
    -------
    (c1, c2, distance) : tuple[int, int, float]
        Best bridge node pair and its distance.
    """
    actual_seeds = min(n_seeds, len(nodes_a), len(nodes_b))
    seeds_a = rng.choice(nodes_a, size=actual_seeds, replace=False)
    seeds_b = rng.choice(nodes_b, size=actual_seeds, replace=False)

    best = None
    for sa, sb in zip(seeds_a, seeds_b):
        c1, c2 = _find_bridge_nodes(sa, sb, pos, graph, metric)
        w = cdist(pos[[c1]], pos[[c2]], metric=metric).item()
        if best is None or w < best[2]:
            best = (c1, c2, w)

    return best


def merge_components_approximate(
    graph: csr_matrix,
    pos: np.ndarray,
    n_seeds: int = 5,
    metric: str = "euclidean",
    random_state: Optional[int] = None,
) -> csr_matrix:
    """
    Merge disconnected components of a sparse CSR geometric graph with
    MST-like bridge edges found via Borůvka-style greedy hill-climbing.

    Each round, every component finds its cheapest bridge to any other
    component using multiple random seed pairs. The cheapest bridge per
    component is committed, components are recomputed, and the process
    repeats until the graph is fully connected.

    Parameters
    ----------
    graph : csr_matrix
        Adjacency matrix of the geometric graph (n x n). Treated as
        undirected; the matrix need not be symmetric on input, but
        bridge edges are added symmetrically.
    pos : np.ndarray
        Node positions, shape (n, d).
    n_seeds : int, optional
        Number of random seed pairs to try per component pair per round.
        Higher values reduce the chance of poor local minima at the cost
        of more hill-climb calls. Default is 5.
    metric : str
        Any distance metric accepted by `scipy.spatial.distance.cdist`
        (e.g. "euclidean", "cosine", "minkowski"), or "manhattan".
    random_state : int, optional
        Seed for the random number generator. Use for reproducibility.

    Returns
    -------
    csr_matrix
        Copy of the input graph with bridge edges added.
    """
    metric = SCIPY_METRIC_NAMES.get(metric, metric)
    rng = np.random.default_rng(random_state)
    graph = graph.copy()

    while True:
        n_components, labels = connected_components(graph, directed=False)
        if n_components == 1:
            break

        label_to_nodes = {
            label: np.where(labels == label)[0] for label in np.unique(labels)
        }
        label_list = list(label_to_nodes.keys())

        best_bridge = dict()
        for i, label_a in enumerate(label_list):
            for label_b in label_list[i + 1 :]:
                c1, c2, w = _find_best_bridge(
                    nodes_a=label_to_nodes[label_a],
                    nodes_b=label_to_nodes[label_b],
                    pos=pos,
                    graph=graph,
                    n_seeds=n_seeds,
                    metric=metric,
                    rng=rng,
                )

                if label_a not in best_bridge or w < best_bridge[label_a][0]:
                    best_bridge[label_a] = (w, c1, c2)
                if label_b not in best_bridge or w < best_bridge[label_b][0]:
                    best_bridge[label_b] = (w, c1, c2)

        seen = set()
        bridge_rows, bridge_cols, bridge_weights = [], [], []

        for _, (w, c1, c2) in best_bridge.items():
            key = frozenset((c1, c2))
            if key in seen:
                continue
            seen.add(key)
            bridge_rows += [c1, c2]
            bridge_cols += [c2, c1]
            bridge_weights += [w, w]

        bridge_weights = np.maximum(bridge_weights, np.finfo(np.float64).tiny)
        graph_coo = graph.tocoo()
        graph = coo_matrix(
            (
                np.concatenate((graph_coo.data, bridge_weights)),
                (
                    np.concatenate((graph_coo.row, bridge_rows)),
                    np.concatenate((graph_coo.col, bridge_cols)),
                ),
            ),
            shape=graph.shape,
        ).tocsr()

    return graph


def _query_pair(
    pair,
    groups,
    trees,
    pos,
    workers,
):
    """
    Find the exact minimum Euclidean bridge between two components.
    """
    k, i, j = pair

    nodes_i = groups[i]
    nodes_j = groups[j]

    if len(nodes_i) <= len(nodes_j):
        distances, indices = trees[j].query(
            pos[nodes_i],
            k=1,
            workers=workers,
        )

        idx = np.argmin(distances)

        return (
            k,
            nodes_i[idx],
            nodes_j[indices[idx]],
            distances[idx],
        )

    distances, indices = trees[i].query(
        pos[nodes_j],
        k=1,
        workers=workers,
    )

    idx = np.argmin(distances)

    return (
        k,
        nodes_i[indices[idx]],
        nodes_j[idx],
        distances[idx],
    )


def merge_components(
    graph: csr_matrix,
    pos: np.ndarray,
    workers: int = -1,
) -> csr_matrix:
    """
    Connect disconnected components using exact Euclidean minimum
    bridges and Kruskal's minimum spanning tree algorithm.

    Computes the minimum bridge between every pair of original
    components exactly once.

    Component-pair queries can be parallelized using threads.
    """
    graph = graph.copy()
    n = graph.shape[0]

    n_components, labels = connected_components(
        graph,
        directed=False,
    )

    if n_components <= 1:
        return graph

    pos = np.asarray(pos, dtype=np.float64)

    if pos.ndim != 2 or pos.shape[0] != n:
        raise ValueError(
            "pos must have shape (graph.shape[0], n_dimensions)"
        )

    if not np.all(np.isfinite(pos)):
        raise ValueError("pos must contain only finite coordinates")

    # Group points by original component.
    order = np.argsort(labels)
    counts = np.bincount(labels)

    offsets = np.empty(n_components + 1, dtype=np.intp)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])

    groups = [
        order[offsets[i]:offsets[i + 1]]
        for i in range(n_components)
    ]

    # Build one KD-tree per original component.
    trees = [
        cKDTree(pos[nodes])
        for nodes in groups
    ]

    # Precompute all unique component pairs.
    pair_i, pair_j = np.triu_indices(
        n_components,
        k=1,
    )

    n_edges = len(pair_i)

    edge_u = np.empty(n_edges, dtype=np.intp)
    edge_v = np.empty(n_edges, dtype=np.intp)
    edge_dist = np.empty(n_edges, dtype=np.float64)

    pairs = zip(
        range(n_edges),
        pair_i,
        pair_j,
    )

    # Compute all pairwise minimum bridges.
    with ThreadPoolExecutor(
        max_workers=None if workers == -1 else workers
    ) as executor:
        results = executor.map(
            _query_pair,
            pairs,
            [groups] * n_edges,
            [trees] * n_edges,
            [pos] * n_edges,
            [workers] * n_edges,
        )

        for k, u, v, distance in results:
            edge_u[k] = u
            edge_v[k] = v
            edge_dist[k] = distance

    # Sort cached bridges by increasing distance.
    order = np.argsort(edge_dist)

    edge_u = edge_u[order]
    edge_v = edge_v[order]
    edge_dist = edge_dist[order]

    # Kruskal's algorithm over the cached component graph.
    uf = UnionFind(n_components)

    bridge_u = np.empty(n_components - 1, dtype=np.intp)
    bridge_v = np.empty(n_components - 1, dtype=np.intp)
    bridge_w = np.empty(n_components - 1, dtype=np.float64)

    tiny = np.finfo(np.float64).tiny
    accepted = 0

    for u, v, distance in zip(edge_u, edge_v, edge_dist):
        if uf.union(labels[u], labels[v]):
            bridge_u[accepted] = u
            bridge_v[accepted] = v
            bridge_w[accepted] = max(distance, tiny)

            accepted += 1

            if accepted == n_components - 1:
                break

    if accepted != n_components - 1:
        raise RuntimeError("Unable to connect all components")

    # Add all bridges in one sparse matrix construction.
    graph_coo = graph.tocoo()

    graph = coo_matrix(
        (
            np.concatenate((
                graph_coo.data,
                bridge_w,
                bridge_w,
            )),
            (
                np.concatenate((
                    graph_coo.row,
                    bridge_u,
                    bridge_v,
                )),
                np.concatenate((
                    graph_coo.col,
                    bridge_v,
                    bridge_u,
                )),
            ),
        ),
        shape=graph.shape,
    ).tocsr()

    return graph


@njit
def _find_adjacent_cluster(
    comp_nodes,
    cluster_lookup,
    indptr,
    indices,
):
    """
    Find the neighboring cluster with the largest number of
    boundary edges from a disconnected component.
    """
    n_nodes = cluster_lookup.shape[0]

    counts = np.zeros(n_nodes, dtype=np.int64)

    for i in range(comp_nodes.shape[0]):
        node = comp_nodes[i]
        start = indptr[node]
        end = indptr[node + 1]

        for ptr in range(start, end):
            nbr = indices[ptr]
            label = cluster_lookup[nbr]

            if label >= 0:
                counts[label] += 1

    best_label = -1
    best_count = 0

    for label in range(n_nodes):
        if counts[label] > best_count:
            best_count = counts[label]
            best_label = label

    return best_label


def merge_disconnected_components(
    labels,
    indptr,
    indices,
    unique_labels,
    modes=None,
):
    """
    Merge disconnected label components, retaining the component with its mode.

    Parameters
    ----------
    modes : array-like, optional
        Mode vertex for each label, indexed by label.
    """
    new_labels = labels.copy()

    for lab in unique_labels:
        mask = new_labels == lab

        if mask.sum() <= 1:
            continue

        comp_id, ncomp = get_connected_components(indptr, indices, mask)

        if ncomp <= 1:
            continue

        sizes = np.bincount(
            comp_id[comp_id >= 0],
            minlength=ncomp,
        )

        keep_comp = sizes.argmax()
        if modes is not None:
            mode_comp = comp_id[modes[lab]]
            if mode_comp >= 0:
                keep_comp = mode_comp

        cluster_lookup = new_labels.astype(np.int64)
        cluster_lookup[new_labels == lab] = -1

        # Process smaller components.
        order = np.argsort(sizes)

        for comp_idx in order:
            if comp_idx == keep_comp:
                continue

            comp_nodes = np.where(comp_id == comp_idx)[0]

            target = _find_adjacent_cluster(
                comp_nodes,
                cluster_lookup,
                indptr,
                indices,
            )

            if target >= 0:
                new_labels[comp_nodes] = target

    return new_labels


@njit(cache=True)
def components_per_label_uf(indptr, indices, labels, n_labels):
    n = labels.shape[0]
    parent = np.arange(n)
    for u in range(n):
        lu = labels[u]
        if lu < 0:
            continue
        for p in range(indptr[u], indptr[u + 1]):
            v = indices[p]
            if labels[v] != lu:
                continue
            a = u
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            b = v
            while parent[b] != b:
                parent[b] = parent[parent[b]]
                b = parent[b]
            if a != b:
                if a < b:
                    parent[b] = a
                else:
                    parent[a] = b
    counts = np.zeros(n_labels, np.int64)
    for i in range(n):
        if labels[i] >= 0 and parent[i] == i:
            counts[labels[i]] += 1
    return counts


def hop_ball(graph: csr_matrix, h: int) -> csr_matrix:
    """
    Boolean matrix of h-hop balls: row v marks every vertex within h hops of v,
    including v itself. Only the final power is kept.
    """
    if h < 1:
        raise ValueError("h must be >= 1.")

    n = graph.shape[0]
    A1 = (graph.astype(bool) + sp.eye(n, format="csr", dtype=bool)).tocsr()

    B = A1
    for _ in range(h - 1):
        B_next = (B @ A1).tocsr()
        if B_next.nnz == B.nnz:
            return B_next
        B = B_next

    return B


def hop_balls(graph: csr_matrix, h_max: int) -> Dict[int, csr_matrix]:
    """
    Boolean k-hop balls for every k = 1..h_max.
    """
    return {h: hop_ball(graph, h) for h in range(1, h_max + 1)}
