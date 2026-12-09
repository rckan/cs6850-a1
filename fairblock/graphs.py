"""Network generation and loaders.

Every function returns (G, groups): G is a simple undirected graph with nodes
0..n-1 (what model.sample_worlds needs), and groups[v] is "H" or "L", the
label model.node_acceptance uses to pick a mean acceptance.
"""

import io
import urllib.request
import zipfile
from pathlib import Path

import networkx as nx
import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"  # downloads cached here (git-ignored)
POLBLOGS_URL = "https://websites.umich.edu/~mejn/netdata/polblogs.zip"
EMAIL_EU_URL = "https://snap.stanford.edu/data/"
EMAIL_EU_FILES = ("email-Eu-core.txt.gz", "email-Eu-core-department-labels.txt.gz")


def two_group_sbm(n_high, n_low, p_in, p_out, seed=None):
    """Two-community SBM. Returns (G, groups) where groups[v] is "H" or "L".

    Nodes 0..n_high-1 are group H (high acceptance), the rest group L.
    """
    G = nx.stochastic_block_model(
        [n_high, n_low], [[p_in, p_out], [p_out, p_in]], seed=seed
    )
    groups = np.array(["H"] * n_high + ["L"] * n_low)
    return G, groups


def sbm_fixed_degree(n_high, n_low, ratio, mean_degree, seed=None):
    """Two-group SBM with p_out = ratio * p_in, scaled so the expected mean degree
    is mean_degree whatever the ratio. Lets a homophily sweep change only how
    edges are split between and within groups, not how dense the network is.
    """
    p_in, p_out = sbm_probs(n_high, n_low, ratio, mean_degree)
    return two_group_sbm(n_high, n_low, p_in, p_out, seed=seed)


def sbm_probs(n_high, n_low, ratio, mean_degree):
    """(p_in, p_out) with p_out / p_in = ratio and expected mean degree mean_degree."""
    n = n_high + n_low
    within = n_high * (n_high - 1) / 2 + n_low * (n_low - 1) / 2
    between = n_high * n_low
    p_in = mean_degree * n / 2 / (within + ratio * between)
    if not 0 < ratio * p_in <= p_in <= 1:
        raise ValueError(f"no valid SBM for ratio={ratio}, mean_degree={mean_degree}")
    return p_in, ratio * p_in


def from_labels(G, labels, low):
    """Largest connected component of G as a simple undirected graph on 0..n-1.

    labels maps each node of G to a category; nodes whose label is `low` become
    group L, everything else group H. Node order follows sorted(G.nodes) so the
    numbering is reproducible.
    """
    U = nx.Graph(G.to_undirected())  # drops parallel edges and direction
    U.remove_edges_from(nx.selfloop_edges(U))
    cc = max(nx.connected_components(U), key=len)
    nodes = sorted(cc)
    index = {v: i for i, v in enumerate(nodes)}
    H = nx.Graph()
    H.add_nodes_from(range(len(nodes)))
    H.add_edges_from((index[u], index[v]) for u, v in U.subgraph(cc).edges)
    groups = np.array(["L" if labels[v] == low else "H" for v in nodes])
    return H, groups


def karate_club(low="Officer"):
    """Zachary's karate club, split by the club each member joined (17 / 17)."""
    G = nx.karate_club_graph()
    return from_labels(G, nx.get_node_attributes(G, "club"), low)


def load_polblogs(low="conservative"):
    """Adamic-Glance political blogs (2004): largest component, 1,222 blogs.

    Links are made undirected. Each blog's side (liberal / conservative) is its
    group; `low` picks which side gets the low mean acceptance. The data file is
    read from data/polblogs.gml, downloaded on first use if possible.
    """
    if low not in ("liberal", "conservative"):
        raise ValueError("low must be 'liberal' or 'conservative'")
    path = DATA / "polblogs.gml"
    if not path.exists():
        DATA.mkdir(exist_ok=True)
        try:
            with urllib.request.urlopen(POLBLOGS_URL, timeout=60) as r:
                zipfile.ZipFile(io.BytesIO(r.read())).extract("polblogs.gml", DATA)
        except OSError as e:
            raise RuntimeError(
                f"could not download {POLBLOGS_URL} ({e}). Download it by hand, e.g.\n"
                f"  curl -L -o polblogs.zip {POLBLOGS_URL} && unzip polblogs.zip polblogs.gml -d {DATA}"
            ) from e
    # The file has duplicate links but does not declare itself a multigraph.
    text = path.read_text().replace("directed 1", "directed 1\n  multigraph 1", 1)
    G = nx.parse_gml(text, label="id")
    side = {v: ("liberal", "conservative")[d["value"]] for v, d in G.nodes(data=True)}
    return from_labels(G, side, low)


# --- Synthetic look-alikes of a labeled network (shielding experiment) ---

def block_sbm(n_high, n_low, p_hh, p_ll, p_hl, seed=None):
    """Two-group SBM with its own edge probability inside H, inside L and across."""
    G = nx.stochastic_block_model([n_high, n_low], [[p_hh, p_hl], [p_hl, p_ll]], seed=seed)
    return G, np.array(["H"] * n_high + ["L"] * n_low)


def group_degrees(G, groups):
    """(within, cross): each node's number of neighbors in its own / the other group."""
    n = G.number_of_nodes()
    within, cross = np.zeros(n, dtype=int), np.zeros(n, dtype=int)
    for u, v in G.edges:
        if groups[u] == groups[v]:
            within[u] += 1
            within[v] += 1
        else:
            cross[u] += 1
            cross[v] += 1
    return within, cross


def within_group_r(G, groups, p):
    """{g: branching factor of an IC cascade that stays inside g}.

    p * E[k(k-1)] / E[k] over within-group degrees k: the mean number of new
    nodes of g a node reached by an edge infects through edges inside g. Below 1
    a rumor dies out inside g on its own, so g's exposure must come from the other
    group, and blocking there shields g.
    """
    within, _ = group_degrees(G, groups)
    out = {}
    for g in ("H", "L"):
        k = within[groups == g].astype(float)
        out[g] = float(p * (k * (k - 1)).mean() / k.mean()) if k.mean() > 0 else 0.0
    return out


def block_matched_sbm(G, groups, seed=None):
    """SBM with G's group sizes and expected edge counts inside H, inside L and across,
    but Poisson degrees: keeps the block structure, drops degree heterogeneity."""
    nh, nl = int((groups == "H").sum()), int((groups == "L").sum())
    m = {"HH": 0, "LL": 0, "HL": 0}
    for u, v in G.edges:
        m["HL" if groups[u] != groups[v] else groups[u] * 2] += 1
    G2, g2 = block_sbm(nh, nl, m["HH"] / (nh * (nh - 1) / 2), m["LL"] / (nl * (nl - 1) / 2), m["HL"] / (nh * nl), seed=seed)
    return G2, g2


def degree_corrected_sbm(G, groups, seed=None):
    """Degree-corrected SBM fitted to G (Chung-Lu within and across groups).

    Node v keeps its group and, in expectation, its numbers of within-group and
    cross-group neighbors: within a group, edge (u, v) appears with probability
    min(1, w_u w_v / sum(w)); across, min(1, c_u c_v / m_cross). Clipping at 1
    slightly lowers the largest hubs' degrees. Node numbering follows G.
    """
    rng = np.random.default_rng(seed)
    n = G.number_of_nodes()
    within, cross = group_degrees(G, groups)
    P = np.zeros((n, n))
    for g in ("H", "L"):
        idx = np.flatnonzero(groups == g)
        w = within[idx].astype(float)
        P[np.ix_(idx, idx)] = np.outer(w, w) / w.sum()
    h, l = np.flatnonzero(groups == "H"), np.flatnonzero(groups == "L")
    m_cross = cross[h].sum()
    if m_cross:
        block = np.outer(cross[h], cross[l]) / m_cross
        P[np.ix_(h, l)] = block
        P[np.ix_(l, h)] = block.T
    np.minimum(P, 1, out=P)
    iu = np.triu_indices(n, k=1)
    keep = rng.random(len(iu[0])) < P[iu]
    G2 = nx.Graph()
    G2.add_nodes_from(range(n))
    G2.add_edges_from(zip(iu[0][keep].tolist(), iu[1][keep].tolist()))
    return G2, groups.copy()


def rewire_within_blocks(G, groups, swaps_per_edge=10, seed=None):
    """Random double-edge swaps that keep every node's numbers of within-group and
    cross-group neighbors (so also the edge counts inside H, inside L and across):
    (a, b), (c, d) -> (a, d), (c, b), only when a, c and b, d are in the same groups.
    Destroys clustering, cores and other higher-order structure."""
    rng = np.random.default_rng(seed)
    edges = [tuple(e) for e in G.edges]
    present = set(frozenset(e) for e in edges)
    m = len(edges)
    for _ in range(swaps_per_edge * m):
        i, j = rng.integers(m, size=2)
        if i == j:
            continue
        a, b = edges[i] if rng.random() < 0.5 else edges[i][::-1]
        c, d = edges[j] if rng.random() < 0.5 else edges[j][::-1]
        if groups[a] != groups[c] or groups[b] != groups[d] or len({a, b, c, d}) < 4:
            continue
        e1, e2 = frozenset((a, d)), frozenset((c, b))
        if e1 in present or e2 in present:
            continue
        present -= {frozenset((a, b)), frozenset((c, d))}
        present |= {e1, e2}
        edges[i], edges[j] = (a, d), (c, b)
    G2 = nx.Graph()
    G2.add_nodes_from(range(G.number_of_nodes()))
    G2.add_edges_from(edges)
    return G2, groups.copy()


def load_email_eu():
    """SNAP email-Eu-core: emails between members of a European research institution,
    labelled by department (42 departments). Largest component, links made undirected.
    Returns (G, departments) with departments[v] an int; H/L is assigned per
    department by the experiment (see experiments.email_eu_fragility). Files are
    read from data/, downloaded on first use if possible.
    """
    import gzip

    DATA.mkdir(exist_ok=True)
    for name in EMAIL_EU_FILES:
        path = DATA / name
        if not path.exists():
            try:
                with urllib.request.urlopen(EMAIL_EU_URL + name, timeout=60) as r:
                    path.write_bytes(r.read())
            except OSError as e:
                raise RuntimeError(
                    f"could not download {EMAIL_EU_URL + name} ({e}). Download it by hand, e.g.\n"
                    f"  curl -L -o {path} {EMAIL_EU_URL + name}"
                ) from e
    edges = gzip.open(DATA / EMAIL_EU_FILES[0], "rt").read().split()
    labels = gzip.open(DATA / EMAIL_EU_FILES[1], "rt").read().split()
    dept = {int(labels[i]): int(labels[i + 1]) for i in range(0, len(labels), 2)}
    G = nx.Graph()
    G.add_edges_from((int(edges[i]), int(edges[i + 1])) for i in range(0, len(edges), 2))
    G.remove_edges_from(nx.selfloop_edges(G))
    cc = sorted(max(nx.connected_components(G), key=len))
    index = {v: i for i, v in enumerate(cc)}
    H = nx.Graph()
    H.add_nodes_from(range(len(cc)))
    H.add_edges_from((index[u], index[v]) for u, v in G.subgraph(cc).edges)
    return H, np.array([dept[v] for v in cc])
