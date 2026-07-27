"""
Network Analysis Module
Uses Jingbo's full knowledge graph for graph analysis
"""
import networkx as nx
import numpy as np
from typing import List, Dict, Any, Tuple
from collections import Counter


class NetworkAnalyzer:
    def __init__(self, data_loader=None):
        self.graph = None
        self.data_loader = data_loader
        self._build_graph()

    def _build_graph(self):
        """Build knowledge graph from Jingbo's data"""
        self.graph = nx.DiGraph()

        if self.data_loader is None:
            return

        # Add nodes from KG
        kg_nodes = self.data_loader.get_kg_nodes()
        for node_id, data in kg_nodes.items():
            self.graph.add_node(
                node_id,
                type=data.get('type', 'unknown'),
                label=data.get('name', node_id),
                description=data.get('description', ''),
                domain=data.get('domain', ''),
                tier=data.get('tier', ''),
            )

        # Add edges from KG
        kg_edges = self.data_loader.get_kg_edges()
        for edge in kg_edges:
            self.graph.add_edge(
                edge['source'],
                edge['target'],
                relation=edge['relation'],
                weight=edge.get('weight', 1),
            )

    def get_knowledge_graph(self):
        return self.graph

    def get_graph_stats(self) -> Dict[str, Any]:
        """Get comprehensive graph statistics"""
        if self.graph is None or len(self.graph.nodes()) == 0:
            return {"error": "Graph not initialized"}

        # Node type distribution
        type_counts = Counter()
        for node in self.graph.nodes():
            nt = self.graph.nodes[node].get('type', 'unknown')
            type_counts[nt] += 1

        # Relation type distribution
        relation_counts = Counter()
        for u, v, data in self.graph.edges(data=True):
            rel = data.get('relation', 'unknown')
            relation_counts[rel] += 1

        # Concept domain distribution
        domain_counts = Counter()
        for node in self.graph.nodes():
            d = self.graph.nodes[node].get('domain', '')
            if d:
                domain_counts[d] += 1

        # Concept tier distribution
        tier_counts = Counter()
        for node in self.graph.nodes():
            t = self.graph.nodes[node].get('tier', '')
            if t:
                tier_counts[t] += 1

        return {
            "total_nodes": len(self.graph.nodes()),
            "total_edges": len(self.graph.edges()),
            "density": nx.density(self.graph),
            "node_types": dict(type_counts),
            "relation_types": dict(relation_counts),
            "concept_domains": dict(domain_counts),
            "concept_tiers": dict(tier_counts),
            "weakly_connected": nx.number_weakly_connected_components(self.graph),
        }

    def detect_communities(self) -> Dict[str, Any]:
        """Community detection using Louvain algorithm on undirected version"""
        if self.graph is None or len(self.graph.nodes()) == 0:
            return {"error": "Graph not initialized"}

        try:
            # Convert to undirected for community detection
            G_undirected = self.graph.to_undirected()
            communities = nx.community.louvain_communities(G_undirected, seed=42)

            community_dict = {}
            for i, community in enumerate(communities):
                for node in community:
                    community_dict[node] = i

            modularity = nx.community.modularity(G_undirected, communities)

            # Get community details
            community_details = []
            for i, community in enumerate(communities):
                nodes_in_comm = list(community)
                type_counts = Counter()
                for node in nodes_in_comm:
                    nt = self.graph.nodes[node].get('type', 'unknown')
                    type_counts[nt] += 1

                # Get representative nodes (highest degree)
                degrees = [(n, G_undirected.degree(n)) for n in nodes_in_comm]
                degrees.sort(key=lambda x: x[1], reverse=True)
                top_nodes = [n for n, _ in degrees[:5]]

                community_details.append({
                    "id": i,
                    "size": len(nodes_in_comm),
                    "type_distribution": dict(type_counts),
                    "top_nodes": top_nodes,
                    "top_node_labels": [
                        self.graph.nodes[n].get('label', n) for n in top_nodes
                    ],
                })

            community_details.sort(key=lambda x: x["size"], reverse=True)

            return {
                "communities": community_dict,
                "num_communities": len(communities),
                "modularity": modularity,
                "community_details": community_details[:20],
            }
        except Exception as e:
            return {"error": str(e)}

    def compute_centrality(self) -> Dict[str, Any]:
        """Compute centrality measures"""
        if self.graph is None or len(self.graph.nodes()) == 0:
            return {"error": "Graph not initialized"}

        try:
            G_undirected = self.graph.to_undirected()

            degree_centrality = nx.degree_centrality(G_undirected)
            betweenness_centrality = nx.betweenness_centrality(G_undirected, k=100)
            pagerank = nx.pagerank(self.graph, alpha=0.85)

            # Top nodes by each metric
            top_by_degree = sorted(degree_centrality.items(), key=lambda x: x[1], reverse=True)[:15]
            top_by_betweenness = sorted(betweenness_centrality.items(), key=lambda x: x[1], reverse=True)[:15]
            top_by_pagerank = sorted(pagerank.items(), key=lambda x: x[1], reverse=True)[:15]

            def format_top(top_list):
                return [
                    {
                        "node_id": node,
                        "label": self.graph.nodes[node].get('label', node),
                        "type": self.graph.nodes[node].get('type', 'unknown'),
                        "score": score,
                    }
                    for node, score in top_list
                ]

            return {
                "top_by_degree": format_top(top_by_degree),
                "top_by_betweenness": format_top(top_by_betweenness),
                "top_by_pagerank": format_top(top_by_pagerank),
            }
        except Exception as e:
            return {"error": str(e)}

    def node_classification(self) -> Dict[str, Any]:
        """
        Node classification: predict concept domain and tier
        Uses feature-based KNN on concept embeddings
        """
        if self.graph is None:
            return {"error": "Graph not initialized"}

        concept_nodes = [
            n for n in self.graph.nodes()
            if self.graph.nodes[n].get('type') == 'concept'
        ]

        # Get feature vectors for concept nodes
        features = self.data_loader.get_kg_features() if self.data_loader else None

        if features is None or len(features) == 0:
            return {"error": "No feature vectors available for node classification"}

        # Filter to concept nodes that have features
        concept_features = {}
        for node in concept_nodes:
            if node in features.index:
                concept_features[node] = features.loc[node].values

        if len(concept_features) < 2:
            return {"error": "Not enough concept nodes with features"}

        # Build feature matrix and labels
        node_ids = list(concept_features.keys())
        feature_matrix = np.array([concept_features[n] for n in node_ids])

        # Get domain and tier labels
        domains = [self.graph.nodes[n].get('domain', '') for n in node_ids]
        tiers = [self.graph.nodes[n].get('tier', '') for n in node_ids]

        # KNN classification using cosine similarity
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.preprocessing import normalize
        from sklearn.model_selection import cross_val_score

        # Normalize features for cosine similarity
        feature_normalized = normalize(feature_matrix)

        # Domain classification
        domain_labeled = [(i, d) for i, d in enumerate(domains) if d]
        if len(domain_labeled) > 1:
            domain_indices = [i for i, _ in domain_labeled]
            domain_labels = [d for _, d in domain_labeled]
            X_domain = feature_normalized[domain_indices]
            y_domain = domain_labels

            # Use cross-validation to estimate accuracy
            k = min(5, len(set(y_domain)))
            if len(domain_labeled) >= k * 2:
                knn_domain = KNeighborsClassifier(n_neighbors=k, metric='cosine')
                domain_scores = cross_val_score(knn_domain, X_domain, y_domain, cv=min(5, len(domain_labeled)), scoring='accuracy')
                domain_accuracy = domain_scores.mean()
            else:
                # Too few samples, use leave-one-out
                knn_domain = KNeighborsClassifier(n_neighbors=1, metric='cosine')
                domain_accuracy = 0.0
                for i in range(len(domain_labeled)):
                    train_idx = [j for j in range(len(domain_labeled)) if j != i]
                    if len(train_idx) == 0:
                        continue
                    knn_domain.fit(X_domain[train_idx], [y_domain[j] for j in train_idx])
                    pred = knn_domain.predict([X_domain[i]])[0]
                    if pred == y_domain[i]:
                        domain_accuracy += 1
                domain_accuracy /= len(domain_labeled)
        else:
            domain_accuracy = 0.0

        # Tier classification
        tier_labeled = [(i, t) for i, t in enumerate(tiers) if t]
        if len(tier_labeled) > 1:
            tier_indices = [i for i, _ in tier_labeled]
            tier_labels = [t for _, t in tier_labeled]
            X_tier = feature_normalized[tier_indices]
            y_tier = tier_labels

            k = min(5, len(set(y_tier)))
            if len(tier_labeled) >= k * 2:
                knn_tier = KNeighborsClassifier(n_neighbors=k, metric='cosine')
                tier_scores = cross_val_score(knn_tier, X_tier, y_tier, cv=min(5, len(tier_labeled)), scoring='accuracy')
                tier_accuracy = tier_scores.mean()
            else:
                knn_tier = KNeighborsClassifier(n_neighbors=1, metric='cosine')
                tier_accuracy = 0.0
                for i in range(len(tier_labeled)):
                    train_idx = [j for j in range(len(tier_labeled)) if j != i]
                    if len(train_idx) == 0:
                        continue
                    knn_tier.fit(X_tier[train_idx], [y_tier[j] for j in train_idx])
                    pred = knn_tier.predict([X_tier[i]])[0]
                    if pred == y_tier[i]:
                        tier_accuracy += 1
                tier_accuracy /= len(tier_labeled)
        else:
            tier_accuracy = 0.0

        # Build predictions table
        predictions = []
        for i, node in enumerate(node_ids):
            predictions.append({
                "node_id": node,
                "label": self.graph.nodes[node].get('label', node),
                "actual_domain": domains[i],
                "actual_tier": tiers[i],
                "num_neighbors": len(list(self.graph.to_undirected().neighbors(node))),
            })

        return {
            "total_concepts": len(concept_nodes),
            "labeled_concepts": len([d for d in domains if d]),
            "domain_accuracy": domain_accuracy,
            "tier_accuracy": tier_accuracy,
            "predictions": predictions[:50],
            "method": "KNN with cosine similarity on 128-d embeddings",
        }

    def link_prediction(self, source_node: str = None) -> Dict[str, Any]:
        """
        Link prediction: predict missing edges
        Uses common neighbors, Jaccard, and Adamic-Adar
        """
        if self.graph is None:
            return {"error": "Graph not initialized"}

        G_undirected = self.graph.to_undirected()

        # If no source specified, use top concepts
        if source_node is None:
            concepts = [
                n for n in self.graph.nodes()
                if self.graph.nodes[n].get('type') == 'concept'
            ]
            # Pick a high-degree concept
            degrees = [(n, G_undirected.degree(n)) for n in concepts]
            degrees.sort(key=lambda x: x[1], reverse=True)
            source_node = degrees[0][0] if degrees else None

        if source_node is None or source_node not in self.graph:
            return {"error": "Source node not found"}

        # Get potential targets (nodes not directly connected)
        connected = set(self.graph.neighbors(source_node))
        potential_targets = [
            n for n in self.graph.nodes()
            if n != source_node and n not in connected
        ]

        # Score using multiple metrics
        predictions = []
        for target in potential_targets:
            common = len(list(nx.common_neighbors(G_undirected, source_node, target)))
            if common == 0:
                continue

            jaccard = list(nx.jaccard_coefficient(G_undirected, [(source_node, target)]))
            jaccard_score = jaccard[0][2] if jaccard else 0

            aa = list(nx.adamic_adar_index(G_undirected, [(source_node, target)]))
            aa_score = aa[0][2] if aa else 0

            predictions.append({
                "target_id": target,
                "target_label": self.graph.nodes[target].get('label', target),
                "target_type": self.graph.nodes[target].get('type', 'unknown'),
                "common_neighbors": common,
                "jaccard_score": jaccard_score,
                "adamic_adar_score": aa_score,
                "combined_score": common + jaccard_score + aa_score,
            })

        predictions.sort(key=lambda x: x["combined_score"], reverse=True)

        return {
            "source_node": source_node,
            "source_label": self.graph.nodes[source_node].get('label', source_node),
            "predictions": predictions[:20],
        }

    def concept_hotness(self) -> Dict[str, Any]:
        """
        Concept hotness analysis: which concepts are most in-demand
        Based on how many jobs require them and their edge weights
        """
        if self.graph is None:
            return {"error": "Graph not initialized"}

        concept_nodes = [
            n for n in self.graph.nodes()
            if self.graph.nodes[n].get('type') == 'concept'
        ]

        hotness = []
        for node in concept_nodes:
            # Count job connections (required_by edges)
            job_connections = 0
            total_weight = 0
            for neighbor in self.graph.neighbors(node):
                if self.graph.nodes[neighbor].get('type') == 'job':
                    edge_data = self.graph.get_edge_data(node, neighbor)
                    w = edge_data.get('weight', 1) if edge_data else 1
                    job_connections += 1
                    total_weight += w

            hotness.append({
                "node_id": node,
                "label": self.graph.nodes[node].get('label', node),
                "domain": self.graph.nodes[node].get('domain', ''),
                "tier": self.graph.nodes[node].get('tier', ''),
                "job_connections": job_connections,
                "total_weight": total_weight,
                "hotness_score": total_weight,
            })

        hotness.sort(key=lambda x: x["hotness_score"], reverse=True)

        return {
            "top_concepts": hotness[:20],
            "by_domain": self._group_by_domain(hotness),
        }

    def _group_by_domain(self, hotness_list):
        """Group concepts by domain"""
        domains = {}
        for item in hotness_list:
            d = item.get('domain', 'unknown')
            if d not in domains:
                domains[d] = []
            domains[d].append(item)
        return {d: items[:5] for d, items in domains.items()}
