# -*- coding: utf-8 -*-
"""71_hierarchical_softmax_spectral: binary hierarchical-softmax tree.

Builds a deterministic binary tree over the 1024 BPE tokens by agglomerative
(average-linkage) clustering of the TRAIN-only PPMI rows, exactly reusing the
tokenizer + co-occurrence recipe of 70_spectral_ppmi_init (W=8, shift k=1,
val tokens excluded).  Leaves = token ids 0..1023; internal nodes = 1023.

Outputs:
  hier_tree.bin  -- compact tree structure consumed by the C++ model
                    (magic, version, vocab, max_depth, per-token L/R path)
  hier_tree.json -- full structure (internal nodes, children, leaves, depths)
                    + statistics (mean/max depth, entropy, merge stats)
"""
import json
import math
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
DATA = os.path.join(ROOT, "data")

K = 1024          # vocab size
W = 8             # co-occurrence window
SHIFT_K = 1       # PPMI shift
MAGIC = 0x31525448  # "HTR1" little-endian
VERSION = 1


# --- tokenizer replica (from 70_spectral_ppmi_init/build_ppmi_init.py) ---
def load_bpe(path):
    with open(path, "r", encoding="ascii") as f:
        lines = f.read().split("\n")
    assert lines[0].strip() == "llmbpe 1", repr(lines[0])
    assert lines[1].strip().startswith("merges"), repr(lines[1])
    n = int(lines[1].split()[1])
    merges = []
    for i in range(n):
        left, right = lines[2 + i].split()
        merges.append((int(left), int(right)))
    return merges


def is_space(b):
    return b in (32, 9, 10, 13, 11, 12)


def is_letter(b):
    return (97 <= b <= 122) or (65 <= b <= 90) or b >= 0x80


def is_digit(b):
    return 48 <= b <= 57


def pre_tokenize(text):
    chunks = []
    i = 0
    n = len(text)
    while i < n:
        start = i
        if text[i] == 32 and i + 1 < n and not is_space(text[i + 1]):
            i += 1
        head = text[i]
        if is_letter(head):
            j = i
            while j < n and is_letter(text[j]):
                j += 1
            chunks.append(bytes(text[start:j]))
            i = j
        elif is_digit(head):
            j = i
            while j < n and is_digit(text[j]):
                j += 1
            chunks.append(bytes(text[start:j]))
            i = j
        elif is_space(head):
            j = i
            while j < n and is_space(text[j]):
                j += 1
            chunks.append(bytes(text[start:j]))
            i = j
        else:
            chunks.append(bytes(text[start:i + 1]))
            i += 1
    return chunks


def apply_merges(chunk, merges, rank, cache):
    cached = cache.get(chunk)
    if cached is not None:
        return cached
    syms = list(chunk)
    while True:
        best = -1
        for i in range(len(syms) - 1):
            r = rank.get((syms[i], syms[i + 1]))
            if r is not None and (best < 0 or r < best):
                best = r
        if best < 0:
            break
        left, right = merges[best]
        new = 259 + best
        out = []
        i = 0
        while i < len(syms):
            if i + 1 < len(syms) and syms[i] == left and syms[i + 1] == right:
                out.append(new)
                i += 2
            else:
                out.append(syms[i])
                i += 1
        syms = out
    cache[chunk] = syms
    return syms


def tokenize(text, merges, rank):
    tokens = []
    cache = {}
    for chunk in pre_tokenize(text):
        tokens.extend(apply_merges(chunk, merges, rank, cache))
    return tokens


def build_ppmi():
    merges = load_bpe(os.path.join(DATA, "shakespeare-1024.bpe"))
    rank = {(l, r): i for i, (l, r) in enumerate(merges)}
    assert 259 + len(merges) == K, (259 + len(merges), K)
    with open(os.path.join(DATA, "tinyshakespeare.txt"), "rb") as f:
        text = f.read()
    tokens = tokenize(text, merges, rank)
    n = len(tokens)
    split = int(n * 0.9)
    train = np.asarray(tokens[:split], dtype=np.int64)
    assert train.max() < K and train.min() >= 0

    cooc = np.zeros((K, K), dtype=np.float64)
    for d in range(1, W + 1):
        a = train[:-d]
        b = train[d:]
        cooc += np.bincount(a * K + b, minlength=K * K).reshape(K, K)
    cooc = cooc + cooc.T
    row = cooc.sum(axis=1)
    col = cooc.sum(axis=0)
    total = cooc.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log((cooc * total) / (row[:, None] * col[None, :]))
    pmi[~np.isfinite(pmi)] = 0.0
    ppmi = np.maximum(pmi - math.log(SHIFT_K), 0.0)
    return ppmi, n, split


class Node:
    __slots__ = ("left", "right", "token", "size")

    def __init__(self, left=None, right=None, token=None):
        self.left = left
        self.right = right
        self.token = token
        self.size = 1 if token is not None else left.size + right.size


def main():
    os.makedirs(HERE, exist_ok=True)
    ppmi, n_total, n_train = build_ppmi()
    norms = np.sqrt(np.sum(ppmi * ppmi, axis=1))
    zero_rows = int(np.sum(norms < 1e-12))
    safe = np.maximum(norms[:, None], 1e-12)
    unit = ppmi / safe
    unit[norms < 1e-12] = 0.0
    sim = unit @ unit.T
    np.fill_diagonal(sim, 1.0)
    # zero-norm rows have cosine 0 with everything (distance 1.0)
    dist = 1.0 - sim
    dist = np.clip(dist, 0.0, 2.0)
    np.fill_diagonal(dist, 0.0)

    # Agglomerative Ward clustering on the normalized PPMI rows (unit vectors,
    # Euclidean distance = sqrt(2 - 2*cos)) for the tokens seen in train.
    # The 217 tokens with an all-zero PPMI row have no cosine geometry; Ward
    # would chain them into a depth-217 caterpillar, so they are grouped into
    # a deterministic balanced subtree by token id and attached at the root
    # (root split = {seen in train} vs {unseen in train}).
    from scipy.cluster.hierarchy import linkage, to_tree
    from scipy.spatial.distance import pdist

    nonzero_idx = np.where(norms >= 1e-12)[0]
    zero_idx = np.where(norms < 1e-12)[0]

    def scipy_to_node(cluster):
        if cluster.is_leaf():
            return Node(token=int(nonzero_idx[int(cluster.id)]))
        return Node(scipy_to_node(cluster.left), scipy_to_node(cluster.right))

    def build_balanced(ids):
        if len(ids) == 1:
            return Node(token=int(ids[0]))
        mid = len(ids) // 2
        return Node(build_balanced(ids[:mid]), build_balanced(ids[mid:]))

    if len(nonzero_idx) >= 2:
        Z = linkage(pdist(unit[nonzero_idx], "euclidean"), method="ward")
        nonzero_root = scipy_to_node(to_tree(Z, rd=False))
        merge_d = Z[:, 2].copy()
        merge_sizes = np.zeros(K - 1)
        counts = np.ones(2 * len(nonzero_idx) - 1)
        for i, row in enumerate(Z):
            a = int(row[0])
            b = int(row[1])
            c = counts[a] + counts[b]
            counts[len(nonzero_idx) + i] = c
            merge_sizes[i] = c
    else:
        nonzero_root = build_balanced(nonzero_idx) if len(nonzero_idx) else None
        merge_d = np.array([0.0])
        merge_sizes = np.array([float(len(nonzero_idx))])

    zero_root = build_balanced(zero_idx) if len(zero_idx) else None
    if nonzero_root is not None and zero_root is not None:
        root = Node(nonzero_root, zero_root)
    else:
        root = nonzero_root if nonzero_root is not None else zero_root

    paths = [None] * K
    depths = [0] * K
    internals = []

    # assign internal ids in preorder (root = 0); child internal ids > parent.
    # full node id: internal n -> n, leaf token t -> (K - 1) + t.
    next_internal = [0]
    internal_nodes = []  # list of [left_id, right_id] using full ids

    def full_id_leaf(t):
        return (K - 1) + t

    def walk(node, path):
        if node.token is not None:
            paths[node.token] = list(path)
            depths[node.token] = len(path)
            return full_id_leaf(node.token)
        my_id = next_internal[0]
        next_internal[0] += 1
        internal_nodes.append(None)
        path.append(0)
        left = walk(node.left, path)
        path.pop()
        path.append(1)
        right = walk(node.right, path)
        path.pop()
        internal_nodes[my_id] = [left, right]
        return my_id

    root_id = walk(root, [])
    assert root_id == 0
    assert next_internal[0] == K - 1
    assert all(p is not None for p in paths)

    max_depth = max(depths)
    mean_depth = float(np.mean(depths))
    # depth entropy (over leaves) and merge-distance statistics
    dvals, dcounts = np.unique(depths, return_counts=True)
    p = dcounts / float(K)
    depth_entropy = float(-np.sum(p * np.log2(p)))
    # Cluster energy / cut quality: over all internal splits, weighted average
    # cosine similarity of pairs separated by the split (sum |L||R|*cut /
    # C(K,2)); this is simply the mean pairwise cosine over all token pairs,
    # decomposed by the tree's lowest common ancestor.
    cos_full = unit @ unit.T
    cut_pairs = 0.0
    cut_weighted = 0.0
    cut_values = []

    def cuts(node):
        nonlocal cut_pairs, cut_weighted
        if node.token is not None:
            return [node.token]
        left = cuts(node.left)
        right = cuts(node.right)
        li = np.asarray(left, dtype=np.int64)
        ri = np.asarray(right, dtype=np.int64)
        c = float(np.mean(cos_full[np.ix_(li, ri)]))
        cut_values.append(c)
        cut_pairs += float(len(left) * len(right))
        cut_weighted += float(len(left) * len(right)) * c
        return left + right

    cuts(root)
    cluster_energy = cut_weighted / max(cut_pairs, 1.0)

    meta = {
        "experiment": "71_hierarchical_softmax_spectral",
        "vocab_size": K,
        "internal_nodes": K - 1,
        "method": "Ward agglomerative clustering on Euclidean distance between "
                  "normalized PPMI rows (= cosine geometry) for train-seen "
                  "tokens; train-unseen zero rows in a deterministic balanced "
                  "subtree attached at the root",
        "ppmi": {
            "source": "70_spectral_ppmi_init recipe (reused)",
            "window": W,
            "shift_k": SHIFT_K,
            "part": "train only (first 90% tokens; val excluded)",
            "tokens_total": n_total,
            "tokens_train": n_train,
            "zero_rows": zero_rows,
        },
        "depth": {
            "mean": mean_depth,
            "min": int(min(depths)),
            "max": int(max_depth),
            "entropy_bits": depth_entropy,
            "histogram": {str(int(d)): int(c) for d, c in zip(dvals, dcounts)},
        },
        "ward_merge_distance": {
            "mean": float(np.mean(merge_d)),
            "median": float(np.median(merge_d)),
            "min": float(np.min(merge_d)),
            "max": float(np.max(merge_d)),
        },
        "cut_cosine": {
            "mean": float(np.mean(cut_values)),
            "min": float(np.min(cut_values)),
            "max": float(np.max(cut_values)),
        },
        "cluster_energy": cluster_energy,
        "deterministic": True,
        "tree_file": "hier_tree.bin",
    }

    # structure JSON: internal nodes children (full ids), leaves, token paths
    structure = {
        "vocab_size": K,
        "internal_count": K - 1,
        "leaf_base": K - 1,
        "node_id_encoding": "internal n -> n; leaf token t -> (K-1)+t",
        "children": internal_nodes,
        "token_depths": depths,
        "token_paths": ["".join("R" if b else "L" for b in p) for p in paths],
        "left": [c[0] for c in internal_nodes],
        "right": [c[1] for c in internal_nodes],
    }
    with open(os.path.join(HERE, "hier_tree.json"), "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "structure": structure}, f, indent=1)
        f.write("\n")

    with open(os.path.join(HERE, "hier_tree.bin"), "wb") as f:
        f.write(struct.pack("<IIII", MAGIC, VERSION, K, max_depth))
        for t in range(K):
            p = paths[t]
            f.write(struct.pack("<I", len(p)))
            f.write(bytes(p))

    print("vocab=%d internal=%d zero_rows=%d" % (K, K - 1, zero_rows))
    print("depth mean=%.3f min=%d max=%d entropy=%.3f bits" %
          (mean_depth, min(depths), max_depth, depth_entropy))
    print("merge distance mean=%.4f median=%.4f min=%.4f max=%.4f energy=%.4f" %
          (np.mean(merge_d), np.median(merge_d), np.min(merge_d),
           np.max(merge_d), cluster_energy))
    print("saved hier_tree.bin and hier_tree.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
