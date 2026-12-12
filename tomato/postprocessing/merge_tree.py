from collections import deque

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

from tomato.core_ import ToMAToCore


def clf_to_tree(clf: ToMAToCore) -> "MergeTree":
    """
    Build a MergeTree from a fitted ToMAToCore classifier.

    Parameters
    ----------
    clf : ToMAToCore
        A fitted classifier exposing graph_persistence_ and labels_. If it was
        fit with drop_duplicates=True, the tree covers the deduplicated points.

    Returns
    -------
    MergeTree
        The merge tree with node labels set from clf.labels_.
    """
    tree = MergeTree(graph_persistence=clf.graph_persistence_)
    labels = clf.labels_
    duplicate_index = getattr(clf, "duplicate_index_", None)
    if duplicate_index is not None:
        labels = labels[duplicate_index]
    return tree.set_labels(labels)


class MergeTreeNode:
    """
    A single node in a topological merge tree.

    Leaf nodes correspond to critical points (basins) identified during
    0-th order persistence computation. Internal nodes correspond to
    merge events between two child basins, occurring at the function
    value of the connecting saddle.

    Attributes
    ----------
    node_id : int
        Unique identifier for this node. For leaves, this is the
        original critical point index. For internal (merged) nodes,
        this is a synthetic id assigned during tree construction.
    birth : float or None
        Function value at which this component was "born" (the extremal
        value of the surviving critical point for this subtree).
    death : float or None
        Function value at which this component was absorbed into a
        larger one. None for the root, and for nodes that survive their
        merge and live on as their parent.
    value : float or None
        Function value at which this specific merge occurred. None
        for leaves.
    indices : np.ndarray
        Original point indices belonging to this node's subtree. In a
        MergeTree this is a read-only view of an array shared by all nodes.
    children : list[MergeTreeNode]
        Child nodes (empty for leaves).
    parent : MergeTreeNode or None
        Parent node (None for the root).
    labels : np.ndarray or None
        Labels for the original points belonging to this node, looked up on
        access. None until MergeTree.set_labels is called.
    canonical_label : int
        The label shared by all non-noise points of this node, or -1 if they
        have several labels or there are none.
    is_leaf : bool

    Notes
    -----
    __slots__ is used because trees built from large point clouds can
    have many thousands of nodes; the per-instance __dict__ that a
    normal class would carry is unnecessary overhead here. This does mean
    the class is not directly subclassable without also declaring
    __slots__ (or __dict__) on the subclass.
    """

    __slots__ = (
        "node_id",
        "birth",
        "death",
        "value",
        "indices",
        "children",
        "parent",
        "_point_labels",
        "canonical_label",
        "is_leaf",
    )

    def __init__(self, node_id, birth=None, death=None, value=None, indices=None):
        self.node_id = node_id
        self.birth = birth
        self.death = death
        self.value = value
        self.indices = indices if indices is not None else np.array([], dtype=int)
        self.children = []
        self.parent = None
        self._point_labels = None
        self.canonical_label = -1
        self.is_leaf = True

    def add_child(self, child):
        child.parent = self
        self.children.append(child)
        self.is_leaf = False

    @property
    def persistence(self):
        """
        abs(death - birth), or None if this node has no death.
        """
        if self.birth is None or self.death is None:
            return None
        return abs(self.death - self.birth)

    @property
    def labels(self):
        if self._point_labels is None:
            return None
        return self._point_labels[self.indices]

    @property
    def size(self):
        return len(self.indices)

    def __repr__(self):
        kind = "Leaf" if self.is_leaf else "Internal"
        return (
            f"<MergeTreeNode {kind} id={self.node_id} size={self.size} "
            f"birth={self.birth} death={self.death}>"
        )


class MergeTree:
    """
    Tree representation of a fitted GraphPersistence's merge structure.

    Parameters
    ----------
    graph_persistence : GraphPersistence
        A GraphPersistence instance that has already been fit().

    Attributes
    ----------
    nodes : dict[int, MergeTreeNode]
        All nodes in the tree, keyed by node_id.
    root : MergeTreeNode or None
        The root of the tree (the final surviving merged component).
        None only if the tree has not been built.
    """

    def __init__(self, graph_persistence):
        gp = graph_persistence
        required = ("critical_points", "basin_assignment", "f")
        for attr in required:
            if getattr(gp, attr, None) is None:
                raise ValueError(
                    f"GraphPersistence object must be fit before building a "
                    f"MergeTree (missing attribute '{attr}'). Call gp.fit() first."
                )
        self.gp = gp
        self.nodes = {}
        self.root = None
        self._build()

    def _build(self):
        # Group vertices by basin, in ascending order within each
        critical_points = np.asarray(self.gp.critical_points)
        order = np.argsort(self.gp.basin_assignment, kind="stable")
        basins = self.gp.basin_assignment[order]
        starts = np.searchsorted(basins, critical_points, side="left")
        stops = np.searchsorted(basins, critical_points, side="right")

        for cp, start, stop in zip(critical_points.tolist(), starts, stops):
            self.nodes[cp] = MergeTreeNode(
                node_id=cp,
                birth=float(self.gp.f[cp]),
                indices=order[start:stop],
            )

        if not self.nodes:
            return

        merge_events = self._parse_merge_events()
        next_internal_id = max(self.nodes) + 1

        self._active = {node_id: node_id for node_id in self.nodes}

        for dead_id, survivor_id, merge_value in merge_events:
            root_a = self._find_active_ancestor(dead_id)
            root_b = self._find_active_ancestor(survivor_id)
            node_a = self.nodes[root_a]
            node_b = self.nodes[root_b]
            if node_a is node_b:
                continue

            parent_birth = (
                max(node_a.birth, node_b.birth)
                if self.gp.ascending
                else min(node_a.birth, node_b.birth)
            )
            parent = MergeTreeNode(
                node_id=next_internal_id,
                birth=parent_birth,
                value=merge_value,
            )

            node_a.death = merge_value
            parent.add_child(node_a)
            parent.add_child(node_b)

            self.nodes[parent.node_id] = parent
            self._active[parent.node_id] = parent.node_id
            self._active[root_a] = parent.node_id
            self._active[root_b] = parent.node_id
            self.root = parent

            next_internal_id += 1

        roots = [node for node in self.nodes.values() if node.parent is None]
        if len(roots) == 1:
            self.root = roots[0]
        elif len(roots) > 1:
            roots.sort(
                key=lambda root: min(
                    node.indices[0] for node in self.preorder(root) if node.is_leaf
                )
            )
            dummy_root = MergeTreeNode(node_id=next_internal_id)
            for node in roots:
                dummy_root.add_child(node)
            self.nodes[dummy_root.node_id] = dummy_root
            self.root = dummy_root

        del self._active
        self._share_indices()

    def _share_indices(self):
        """
        Give every node its point indices as a view of one shared array.

        The points of any subtree are contiguous when leaves are laid out in
        traversal order, so only the leaves need indices beforehand, and memory
        stays linear however deep the tree is.
        """
        if self.root is None:
            return

        shared = np.concatenate([leaf.indices for leaf in self.get_leaves()])
        shared.setflags(write=False)

        spans = {}
        stop = 0
        for node in self.postorder():
            if node.is_leaf:
                start, stop = stop, stop + len(node.indices)
            else:
                start = spans[node.children[0].node_id]
            spans[node.node_id] = start
            node.indices = shared[start:stop]

    def _find_active_ancestor(self, node_id):
        """
        Return the id of the current top-most (not yet merged) ancestor
        of node_id, using union-find with path compression.

        Only valid while self._active exists, i.e. during _build.
        """
        root = node_id
        while self._active[root] != root:
            root = self._active[root]
        while self._active[node_id] != root:
            self._active[node_id], node_id = root, self._active[node_id]
        return root

    def _parse_merge_events(self):
        """
        Normalize graph_persistence.merge_tree_ into a flat list of
        (dead_id, survivor_id, merge_value) triples.
        """
        return [
            (int(dead), int(survivor), float(h))
            for dead, survivor, h, _ in self.gp.merge_tree_
        ]

    def get_node(self, node_id):
        """
        Return the node with the given id.
        """
        return self.nodes[node_id]

    def get_leaves(self):
        """
        Return all leaf nodes (original critical points/basins).
        """
        return [node for node in self.preorder() if node.is_leaf]

    def indices_at(self, node_id):
        """
        Return the array of original point indices under a given node.
        """
        return self.nodes[node_id].indices

    def set_labels(self, labels):
        """
        Set the labels associated with every node in the tree.

        Parameters
        ----------
        labels : array-like of shape (n_samples,)
            A label for every point in the dataset used to build the tree.
            Noise points (-1) are ignored when choosing canonical labels.

        Returns
        -------
        MergeTree
            This tree, to allow method chaining.
        """
        labels = np.asarray(labels)
        self._labels = labels

        n_samples = self.gp.f.shape[0]
        if labels.ndim != 1 or labels.shape[0] != n_samples:
            raise ValueError(
                "labels must be a one-dimensional array with one label "
                f"for each dataset point ({n_samples})"
            )

        # Per node: its one non-noise label, -1 if it has several, None if it has
        # none. All-noise nodes must not hide the label of the rest of a branch.
        found = {}
        basin_ids = set(self._basin_ids())
        for node in self.postorder():
            if node.is_leaf or node.node_id in basin_ids:
                values = labels[node.indices]
                values = values[values != -1]
                if not values.size:
                    label = None
                else:
                    label = values[0] if (values == values[0]).all() else -1
            else:
                child_labels = {found[child.node_id] for child in node.children}
                child_labels.discard(None)
                if not child_labels:
                    label = None
                else:
                    label = child_labels.pop() if len(child_labels) == 1 else -1

            found[node.node_id] = label
            node._point_labels = labels
            node.canonical_label = -1 if label is None else label
        return self

    def _basin_ids(self):
        """
        Ids of the critical points present as nodes in this tree.
        """
        critical_points = (int(cp) for cp in self.gp.critical_points)
        return [cp for cp in critical_points if cp in self.nodes]

    def _is_extended(self):
        """
        Whether basins have singleton children (see extend_to_vertices).
        """
        return any(not self.nodes[basin].is_leaf for basin in self._basin_ids())

    def extend_to_vertices(self):
        """
        Extend this tree with a singleton leaf for every graph vertex.

        For every vertex other than the leaf's own critical point, a new leaf
        node is inserted as a child of the leaf it belongs to, with birth equal to that vertex's own
        function value gp.f[v] and no death. If self already has
        labels set (via set_labels), the returned tree has labels set on
        every node, including the new singletons, so canonical_label and
        labels are populated the same way as after set_labels; if not,
        the returned tree is unlabeled just like self.

        Returns
        -------
        MergeTree
            A new tree with one additional leaf per vertex that is not a
            leaf of this one. self is left unmodified.
        """
        if self._is_extended():
            return self

        had_labels = getattr(self, "_labels", None) is not None
        labels = self._labels if had_labels else None

        extended = MergeTree.__new__(MergeTree)
        extended.gp = self.gp
        extended.nodes = {}
        extended.root = None

        # Singleton ids must not collide with vertex ids, since critical points
        # removed by prune() are no longer in self.nodes
        next_id = max(max(self.nodes), self.gp.f.shape[0] - 1) + 1

        copies = {}
        for node in self.postorder():
            copy = MergeTreeNode(
                node_id=node.node_id,
                birth=node.birth,
                death=node.death,
                value=node.value,
                indices=node.indices,
            )
            copies[node.node_id] = copy
            for child in node.children:
                copy.add_child(copies[child.node_id])
            extended.nodes[copy.node_id] = copy
            if node is self.root:
                extended.root = copy

        for leaf in self.get_leaves():
            parent = copies[leaf.node_id]
            for i, v in enumerate(leaf.indices.tolist()):
                if v == leaf.node_id:
                    continue
                singleton = MergeTreeNode(
                    node_id=next_id,
                    birth=float(self.gp.f[v]),
                    indices=leaf.indices[i : i + 1],
                )
                next_id += 1
                parent.add_child(singleton)
                extended.nodes[singleton.node_id] = singleton

        if had_labels:
            extended.set_labels(labels)

        return extended

    def depth(self, node):
        """
        Distance from node up to the root.
        """
        d = 0
        cur = node
        while cur.parent is not None:
            cur = cur.parent
            d += 1
        return d

    def _depths(self):
        """
        Compute depth for every node in a single O(n) BFS pass.
        """
        depths = {}
        if self.root is None:
            return depths
        depths[self.root.node_id] = 0
        for node in self.bfs():
            if node.parent is not None:
                depths[node.node_id] = depths[node.parent.node_id] + 1
        return depths

    def height(self):
        """
        Length of the longest root-to-leaf path.
        """
        if self.root is None:
            return 0
        depths = self._depths()
        leaf_ids = (leaf.node_id for leaf in self.get_leaves())
        return max((depths[node_id] for node_id in leaf_ids), default=0)

    def layout(self, use_function_value=False):
        """
        Calculate xy-coordinates for visualizing the tree.

        Leaves are assigned consecutive x-values in child traversal order.
        Each internal node is placed at the mean x-value of its children. By
        default, y-values place the root at tree height and leaves at zero,
        with one unit per tree level. If use_function_value is true,
        internal nodes use their merge value and leaves use their birth value
        for y instead.

        Children at each internal node are ordered by height (tallest first)
        before leaf x-values are assigned, so that short subtrees end up
        adjacent to their parent's x-position. This keeps the long, steep
        edges from short children from visually crossing over taller
        sibling subtrees.

        Parameters
        ----------
        use_function_value : bool, default=False
            Whether to use function values instead of tree levels for y.

        Returns
        -------
        dict[int, tuple[float, float]]
            Mapping from node id to its (x, y) coordinate.
        """
        if self.root is None:
            return {}

        coordinates = {}

        # Postorder traversal
        node_y = {}
        for leaf in self.get_leaves():
            node_y[leaf.node_id] = leaf.birth if use_function_value else 0.0

        for node in self.postorder():
            if node.is_leaf:
                continue
            if use_function_value:
                y = self._node_f(node)
            else:
                y = 1 + max(node_y[child.node_id] for child in node.children)
            node_y[node.node_id] = y

            # Order children tallest first
            node.children.sort(key=lambda c: node_y[c.node_id], reverse=True)

        # Assign leaf x-values using new child order
        leaf_order = []
        stack = [self.root]
        while stack:
            node = stack.pop()
            if node.is_leaf:
                leaf_order.append(node)
            else:
                stack.extend(reversed(node.children))

        for x, leaf in enumerate(leaf_order):
            coordinates[leaf.node_id] = (float(x), float(node_y[leaf.node_id]))

        # Compute x-values as mean of children
        for node in self.postorder():
            if node.is_leaf:
                continue
            x = np.mean([coordinates[child.node_id][0] for child in node.children])
            coordinates[node.node_id] = (float(x), float(node_y[node.node_id]))

        return coordinates

    def plot(
        self,
        use_function_value=False,
        color_by_label=False,
        show_singletons=False,
        ax=None,
        marker=None,
        marker_size=None,
        marker_color=None,
        line_color=None,
        line_width=None,
        line_style="-",
    ):
        """
        Plot the merge tree.

        Parameters
        ----------
        use_function_value : bool, default=False
            Whether to use function values instead of tree levels for y.
        color_by_label : bool, default=False
            Whether to color nodes according to their canonical label. Nodes
            with canonical label -1 are colored light grey.
        show_singletons : bool, default=False
            Whether to include per-vertex singleton leaves added by
            extend_to_vertices in the plot. When False (the default),
            only basin leaves and merge nodes are drawn, i.e. the tree is
            rendered as if singletons were never added, even if self has
            been extended. When True, singleton leaves are drawn as regular
            leaf nodes, which can be dense for large datasets.
        ax : matplotlib.axes.Axes or None, default=None
            Axes on which to draw the tree. If None, a new figure is created.
        marker : str, default="o"
            Marker style for nodes, passed to Axes.scatter.
        marker_size : float, default=36
            Marker size for nodes, passed to Axes.scatter as s.
        marker_color : str, default="tab:blue"
            Marker color for nodes, used when color_by_label=False.
            Ignored when color_by_label=True.
        line_color : str, default="k"
            Color of the edges connecting nodes.
        line_width : float, default=1.0
            Width of the edges connecting nodes.
        line_style : str, default="-"
            Line style of the edges connecting nodes (e.g. "-", "--",
            ":", "-.").

        Returns
        -------
        matplotlib.figure.Figure or None
            The created figure, or None when an axes object was supplied.
        """
        coordinates = self.layout(use_function_value=use_function_value)
        basin_ids = set(self._basin_ids())

        def _is_singleton(node):
            return node.is_leaf and node.node_id not in basin_ids

        if show_singletons:
            nodes = [
                node for node in self.nodes.values() if node.node_id in coordinates
            ]
        else:
            nodes = [
                node
                for node in self.nodes.values()
                if node.node_id in coordinates and not _is_singleton(node)
            ]

        visible_ids = {node.node_id for node in nodes}
        segments = [
            [coordinates[node.node_id], coordinates[child.node_id]]
            for node in nodes
            for child in node.children
            if child.node_id in visible_ids
        ]

        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = None

        ax.add_collection(
            LineCollection(
                segments,
                colors=line_color,
                linewidths=line_width,
                linestyles=line_style,
                zorder=1,
            )
        )
        colors = marker_color
        if color_by_label:
            canonical_labels = [node.canonical_label for node in nodes]
            unique_labels = sorted(
                list(dict.fromkeys(label for label in canonical_labels if label != -1))
            )
            color_cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
            label_colors = {
                label: color_cycle[index % len(color_cycle)]
                for index, label in enumerate(unique_labels)
            }
            colors = [
                "lightgrey" if label == -1 else label_colors[label]
                for label in canonical_labels
            ]
        ax.scatter(
            [coordinates[node.node_id][0] for node in nodes],
            [coordinates[node.node_id][1] for node in nodes],
            c=colors,
            marker=marker,
            s=marker_size,
            zorder=2,
        )

        ax.xaxis.set_visible(False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["bottom"].set_visible(False)
        ax.set_ylabel("Function Value" if use_function_value else "Height")
        ax.autoscale_view()

        if fig is not None:
            return fig

    def preorder(self, start=None):
        """
        Yield nodes in preorder (parent before children).
        """
        start = start if start is not None else self.root
        if start is None:
            return
        stack = [start]
        while stack:
            node = stack.pop()
            yield node
            stack.extend(reversed(node.children))

    def postorder(self, start=None):
        """
        Yield nodes in postorder (children before parent).
        """
        start = start if start is not None else self.root
        if start is None:
            return

        # Reversed, this visits children left to right and before their parent
        nodes = []
        stack = [start]
        while stack:
            node = stack.pop()
            nodes.append(node)
            stack.extend(node.children)
        yield from reversed(nodes)

    def bfs(self, start=None):
        """
        Yield nodes in breadth-first order.
        """
        start = start if start is not None else self.root
        if start is None:
            return
        queue = deque([start])
        while queue:
            node = queue.popleft()
            yield node
            queue.extend(node.children)

    def __iter__(self):
        return self.preorder()

    def __len__(self):
        return len(self.nodes)

    def __getitem__(self, node_id):
        return self.nodes[node_id]

    def __repr__(self):
        return (
            f"<MergeTree n_nodes={len(self.nodes)} "
            f"n_leaves={len(self.get_leaves())} height={self.height()}>"
        )

    def prune_mapping(self, min_persistence):
        """
        Map every basin to the mode it belongs to after a persistence cut.

        Modes with persistence below min_persistence join the basin they meet
        at their saddle, exactly as ToMATo does when assigning labels. As
        there, persistence is weighted by cluster size if the model was fit
        with use_stability=True.

        Returns
        -------
        dict[int, int]
            Mapping from every basin (critical point) id in the tree to the id
            of its surviving mode.
        """
        persistence = self.gp.persistence
        attachment = self.gp.attachment

        mapping = {}
        for basin in self._basin_ids():
            mode = basin
            while mode in attachment and persistence[mode] < min_persistence:
                mode = attachment[mode]
            mapping[basin] = int(mode)
        return mapping

    def prune(self, min_persistence):
        """
        Merge away low-persistence modes and return the result as a new
        MergeTree instance.

        The leaves of the new tree are the surviving modes, each holding the
        points of every basin merged into it. Its internal nodes are the merges
        between them.

        Parameters
        ----------
        min_persistence : float
            Modes with persistence below this threshold are pruned.

        Returns
        -------
        MergeTree
            A new, unlabeled tree containing only the surviving nodes. self is
            left unmodified. If self has been extended to vertices, so is the
            new tree.
        """
        members = {}
        for basin, mode in self.prune_mapping(min_persistence).items():
            members.setdefault(mode, []).append(self.nodes[basin].indices)

        pruned = MergeTree.__new__(MergeTree)
        pruned.gp = self.gp
        pruned.nodes = {}
        pruned.root = None

        basin_ids = set(self._basin_ids())
        survivors = {}  # node id -> pruned node standing in for its subtree
        for node in self.postorder():
            if node.node_id in basin_ids:
                if node.node_id not in members:
                    continue
                new_node = MergeTreeNode(
                    node_id=node.node_id,
                    birth=node.birth,
                    death=node.death,
                    indices=np.concatenate(members[node.node_id]),
                )
            else:
                children = [
                    survivors[child.node_id]
                    for child in node.children
                    if child.node_id in survivors
                ]
                if not children:
                    continue
                if len(children) == 1:
                    # The merge is gone, so its one surviving child replaces it
                    survivors[node.node_id] = children[0]
                    if node.death is not None:
                        children[0].death = node.death
                    continue
                new_node = MergeTreeNode(
                    node_id=node.node_id,
                    birth=node.birth,
                    death=node.death,
                    value=node.value,
                )
                for child in children:
                    new_node.add_child(child)

            survivors[node.node_id] = new_node
            pruned.nodes[new_node.node_id] = new_node

        if self.root is not None:
            pruned.root = survivors[self.root.node_id]
            pruned._share_indices()

        return pruned.extend_to_vertices() if self._is_extended() else pruned

    def _node_f(self, node):
        """
        The function value associated with a node, for edge-weighting.
        """
        if node.value is not None:
            return node.value
        if node.birth is not None:
            return node.birth
        # Dummy root joining disconnected components: level with the component
        # root closest to it, so that no edge points away from the root
        child_f = [self._node_f(child) for child in node.children]
        return min(child_f) if self.gp.ascending else max(child_f)

    def _edge_weight(self, u, v, weighted):
        """
        Weight of the tree edge between adjacent nodes u and v.
        """
        if not weighted:
            return 1.0
        return abs(self._node_f(u) - self._node_f(v))

    def lca(self, node_a, node_b):
        """
        Return the lowest common ancestor of two nodes.

        Parameters
        ----------
        node_a, node_b : MergeTreeNode

        Returns
        -------
        MergeTreeNode
            The deepest node that is an ancestor of (or equal to) both
            node_a and node_b.
        """
        depths = self._depths()
        a, b = node_a, node_b
        while depths[a.node_id] > depths[b.node_id]:
            a = a.parent
        while depths[b.node_id] > depths[a.node_id]:
            b = b.parent
        while a is not b:
            a = a.parent
            b = b.parent
        return a

    def _path(self, node_a, node_b):
        """
        Return the ordered list of nodes on the tree path from
        node_a to node_b, inclusive, passing through their LCA.
        """
        ancestor = self.lca(node_a, node_b)

        up_a = []
        node = node_a
        while node is not ancestor:
            up_a.append(node)
            node = node.parent
        up_a.append(ancestor)

        down_b = []
        node = node_b
        while node is not ancestor:
            down_b.append(node)
            node = node.parent
        down_b.reverse()

        return up_a + down_b

    def distance(self, node_a, node_b, weighted=False):
        """
        Path distance between two nodes along the tree.

        Parameters
        ----------
        node_a, node_b : MergeTreeNode
        weighted : bool, default=False
            If False, each edge counts as 1 (hop distance). If True,
            each edge is weighted by abs(f(u) - f(v)), the absolute
            difference in function value between its endpoints (birth
            for leaves, merge value for internal nodes).

        Returns
        -------
        float
            The summed edge weight along the unique path between the
            two nodes.
        """
        path = self._path(node_a, node_b)
        return sum(
            self._edge_weight(path[i], path[i + 1], weighted)
            for i in range(len(path) - 1)
        )

    def distances_from(self, node, weighted=False):
        """
        Distance from node to every other node in the tree.

        Parameters
        ----------
        node : MergeTreeNode
        weighted : bool, default=False

        Returns
        -------
        dict[int, float]
            Mapping from node id to its distance from node.
        """
        adjacency = {}
        for n in self.nodes.values():
            for child in n.children:
                adjacency.setdefault(n.node_id, []).append(child)
                adjacency.setdefault(child.node_id, []).append(n)

        distances = {node.node_id: 0.0}
        queue = deque([node])
        while queue:
            current = queue.popleft()
            for neighbor in adjacency.get(current.node_id, []):
                if neighbor.node_id in distances:
                    continue
                distances[neighbor.node_id] = distances[current.node_id] + (
                    self._edge_weight(current, neighbor, weighted)
                )
                queue.append(neighbor)
        return distances

    def distance_matrix(self, weighted=False, nodes=None):
        """
        Pairwise path distances between a set of nodes.

        Parameters
        ----------
        weighted : bool, default=False
        nodes : list[MergeTreeNode] or None, default=None
            Nodes to compute pairwise distances between. Defaults to all
            leaves (the usual "distance between basins/modes" query);
            pass an explicit list to include internal nodes as well.

        Returns
        -------
        matrix : np.ndarray of shape (len(nodes), len(nodes))
        node_ids : list[int]
            node_ids[i] is the id of the node corresponding to row/
            column i of matrix.
        """
        if nodes is None:
            nodes = self.get_leaves()
        node_ids = [node.node_id for node in nodes]

        n = len(nodes)
        matrix = np.zeros((n, n), dtype=float)
        for i, node in enumerate(nodes):
            dists = self.distances_from(node, weighted=weighted)
            for j, other_id in enumerate(node_ids):
                matrix[i, j] = dists[other_id]

        return matrix, node_ids

    def mode_of(self, node):
        """
        Return the nearest ancestor of node (including itself) that
        represents a single mode, i.e. has canonical_label != -1.

        Parameters
        ----------
        node : MergeTreeNode

        Returns
        -------
        MergeTreeNode or None
        """
        current = node
        while current is not None:
            if current.canonical_label != -1:
                return current
            current = current.parent
        return None

    def nearest_common_mode(self, node_a, node_b):
        """
        Return the smallest single-mode ancestor shared by two nodes.

        Parameters
        ----------
        node_a, node_b : MergeTreeNode

        Returns
        -------
        MergeTreeNode or None
        """
        return self.mode_of(self.lca(node_a, node_b))

    def to_networkx(self):
        """
        Convert this tree to a networkx DiGraph.

        Returns
        -------
        networkx.DiGraph
        """
        import networkx as nx

        graph = nx.DiGraph()
        for node in self.nodes.values():
            graph.add_node(
                node.node_id,
                birth=node.birth,
                death=node.death,
                value=node.value,
                size=node.size,
                canonical_label=node.canonical_label,
                is_leaf=node.is_leaf,
            )
        for node in self.nodes.values():
            for child in node.children:
                graph.add_edge(
                    node.node_id,
                    child.node_id,
                    weight=self._edge_weight(node, child, weighted=True),
                )
        return graph

    def to_scipy_sparse(self, weighted=True):
        """
        Convert this tree to a scipy sparse adjacency matrix.

        Parameters
        ----------
        weighted : bool, default=True
            If True, edge entries are abs(f(u) - f(v)); if False,
            edge entries are 1.

        Returns
        -------
        matrix : scipy.sparse.csr_matrix of shape (n_nodes, n_nodes)
        node_ids : list[int]
        """
        from scipy.sparse import coo_matrix

        node_ids = list(self.nodes.keys())
        index_of = {node_id: i for i, node_id in enumerate(node_ids)}

        rows, cols, weights = [], [], []
        for node in self.nodes.values():
            for child in node.children:
                w = self._edge_weight(node, child, weighted)
                i, j = index_of[node.node_id], index_of[child.node_id]
                rows += [i, j]
                cols += [j, i]
                weights += [w, w]

        n = len(node_ids)
        matrix = coo_matrix((weights, (rows, cols)), shape=(n, n)).tocsr()
        return matrix, node_ids
