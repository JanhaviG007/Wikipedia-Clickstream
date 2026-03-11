"""
STEP 5: Network Analysis — Graph of Topic Relationships
Graph centrality measures, community detection, topic clusters
"""

import pandas as pd
import numpy as np
import json
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("STEP 5: NETWORK ANALYSIS")
print("=" * 60)

# ─── LOAD DATA ────────────────────────────────────────────────────
try:
    df_clean = pd.read_csv("clickstream_clean.csv")
    page_stats = pd.read_csv("page_stats.csv")
    doc_assignments = pd.read_csv("doc_topic_assignments.csv")
except:
    from step1_data_collection import df_clean, page_stats
    from step3_lda import doc_assignments

# ─── BUILD ADJACENCY STRUCTURE (without networkx) ────────────────
# We implement graph metrics from scratch for portability

def build_graph(df, min_count=100):
    """Build adjacency list and weight dict from clickstream."""
    # Filter by minimum click threshold
    df_filtered = df[df['count'] >= min_count].copy()
    
    # Build adjacency: node → {neighbor: weight}
    out_edges = {}   # outgoing edges
    in_edges = {}    # incoming edges
    all_nodes = set()
    
    for _, row in df_filtered.iterrows():
        src, tgt, weight = row['prev'], row['curr'], row['count']
        
        # Skip external sources for internal graph
        if src.startswith('other-'):
            continue
        
        all_nodes.add(src)
        all_nodes.add(tgt)
        
        if src not in out_edges:
            out_edges[src] = {}
        if tgt not in in_edges:
            in_edges[tgt] = {}
        
        out_edges[src][tgt] = out_edges[src].get(tgt, 0) + weight
        in_edges[tgt][src] = in_edges[tgt].get(src, 0) + weight
    
    return out_edges, in_edges, list(all_nodes)

print("\nBuilding graph from clickstream...")
out_edges, in_edges, nodes = build_graph(df_clean, min_count=500)
print(f"Graph nodes: {len(nodes)}")
total_edges = sum(len(v) for v in out_edges.values())
print(f"Graph edges: {total_edges}")

# ─── CENTRALITY MEASURES ──────────────────────────────────────────

def compute_degree_centrality(nodes, out_edges, in_edges):
    """Degree centrality: fraction of nodes each node is connected to."""
    n = len(nodes)
    centrality = {}
    for node in nodes:
        out_deg = len(out_edges.get(node, {}))
        in_deg = len(in_edges.get(node, {}))
        total_deg = out_deg + in_deg
        centrality[node] = {
            'in_degree': in_deg,
            'out_degree': out_deg,
            'total_degree': total_deg,
            'in_degree_centrality': in_deg / max(n - 1, 1),
            'out_degree_centrality': out_deg / max(n - 1, 1),
        }
    return centrality

def compute_weighted_degree(nodes, out_edges, in_edges):
    """Strength (weighted degree) of each node."""
    strength = {}
    for node in nodes:
        out_strength = sum(out_edges.get(node, {}).values())
        in_strength = sum(in_edges.get(node, {}).values())
        strength[node] = {
            'in_strength': in_strength,
            'out_strength': out_strength,
            'total_strength': in_strength + out_strength
        }
    return strength

def compute_pagerank(nodes, out_edges, damping=0.85, max_iter=100, tol=1e-6):
    """
    PageRank centrality using power iteration.
    Measures importance based on quality of incoming links.
    """
    n = len(nodes)
    node_idx = {node: i for i, node in enumerate(nodes)}
    
    # Initialize uniform
    ranks = np.ones(n) / n
    
    # Build transition matrix (sparse representation)
    out_totals = {}
    for node in nodes:
        total = sum(out_edges.get(node, {}).values())
        out_totals[node] = max(total, 1)
    
    for iteration in range(max_iter):
        new_ranks = np.ones(n) * (1 - damping) / n
        
        for node in nodes:
            i = node_idx[node]
            # Distribute rank to neighbors
            for neighbor, weight in out_edges.get(node, {}).items():
                if neighbor in node_idx:
                    j = node_idx[neighbor]
                    transfer = damping * ranks[i] * weight / out_totals[node]
                    new_ranks[j] += transfer
        
        # Check convergence
        diff = np.abs(new_ranks - ranks).sum()
        ranks = new_ranks
        if diff < tol:
            print(f"  PageRank converged at iteration {iteration + 1}")
            break
    
    return {node: float(ranks[node_idx[node]]) for node in nodes}

def compute_hub_authority(nodes, out_edges, max_iter=50):
    """
    HITS algorithm: hub scores and authority scores.
    Hubs: pages that link to many good pages
    Authorities: pages that are linked to by many good hubs
    """
    n = len(nodes)
    node_idx = {node: i for i, node in enumerate(nodes)}
    
    hub = np.ones(n)
    auth = np.ones(n)
    
    for _ in range(max_iter):
        # Update authority: sum of hub scores of pointing pages
        new_auth = np.zeros(n)
        for node in nodes:
            i = node_idx[node]
            for neighbor in out_edges.get(node, {}):
                if neighbor in node_idx:
                    j = node_idx[neighbor]
                    new_auth[j] += hub[i]
        
        # Update hub: sum of authority scores of pointed pages
        new_hub = np.zeros(n)
        for node in nodes:
            i = node_idx[node]
            for neighbor in out_edges.get(node, {}):
                if neighbor in node_idx:
                    j = node_idx[neighbor]
                    new_hub[i] += new_auth[j]
        
        # Normalize
        auth_norm = np.linalg.norm(new_auth)
        hub_norm = np.linalg.norm(new_hub)
        
        if auth_norm > 0:
            new_auth /= auth_norm
        if hub_norm > 0:
            new_hub /= hub_norm
        
        hub = new_hub
        auth = new_auth
    
    return (
        {node: float(hub[node_idx[node]]) for node in nodes},
        {node: float(auth[node_idx[node]]) for node in nodes}
    )

print("\nComputing degree centrality...")
degree_centrality = compute_degree_centrality(nodes, out_edges, in_edges)

print("Computing weighted strength...")
strength = compute_weighted_degree(nodes, out_edges, in_edges)

print("Computing PageRank...")
pagerank = compute_pagerank(nodes, out_edges)

print("Computing Hub/Authority scores...")
hub_scores, auth_scores = compute_hub_authority(nodes, out_edges)

# ─── COMPILE NODE METRICS ─────────────────────────────────────────
node_metrics = []
for node in nodes:
    dc = degree_centrality.get(node, {})
    st = strength.get(node, {})
    topic_row = doc_assignments[doc_assignments['page'] == node]
    topic_label = topic_row['dominant_topic_label'].values[0] if len(topic_row) > 0 else "Unknown"
    
    node_metrics.append({
        'page': node,
        'page_display': node.replace('_', ' '),
        'in_degree': dc.get('in_degree', 0),
        'out_degree': dc.get('out_degree', 0),
        'total_degree': dc.get('total_degree', 0),
        'in_strength': st.get('in_strength', 0),
        'out_strength': st.get('out_strength', 0),
        'total_strength': st.get('total_strength', 0),
        'pagerank': pagerank.get(node, 0),
        'hub_score': hub_scores.get(node, 0),
        'authority_score': auth_scores.get(node, 0),
        'topic_label': topic_label,
    })

metrics_df = pd.DataFrame(node_metrics).sort_values('pagerank', ascending=False)

print("\n--- Top 15 Nodes by PageRank ---")
print(metrics_df.head(15)[['page_display', 'pagerank', 'in_degree', 'out_degree', 'topic_label']].to_string(index=False))

# ─── EDGE LIST FOR VISUALIZATION ──────────────────────────────────
edge_list = []
for src, neighbors in out_edges.items():
    for tgt, weight in neighbors.items():
        edge_list.append({'source': src, 'target': tgt, 'weight': int(weight)})

edge_df = pd.DataFrame(edge_list).sort_values('weight', ascending=False)

# ─── SAVE OUTPUTS ─────────────────────────────────────────────────
metrics_df.to_csv("node_metrics.csv", index=False)
edge_df.to_csv("edge_list.csv", index=False)

# Save graph data as JSON for visualization
graph_data = {
    'nodes': metrics_df.head(50).to_dict(orient='records'),
    'edges': edge_df.head(200).to_dict(orient='records'),
}
with open("graph_data.json", "w") as f:
    json.dump(graph_data, f, indent=2)

print("\n✅ Saved: node_metrics.csv, edge_list.csv, graph_data.json")
print(f"\n🏆 Most central page (PageRank): {metrics_df.iloc[0]['page_display']}")
print(f"🔗 Total graph edges analyzed: {len(edge_list)}")
