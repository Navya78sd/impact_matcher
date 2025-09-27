
import seaborn as sns
import matplotlib.pyplot as plt
import networkx as nx

def plot_similarity_heatmap(matcher, df_matches):
    pivot = df_matches.pivot(index="entrepreneur", columns="investor_name", values="similarity").fillna(0)
    plt.figure(figsize=(12, 6))
    sns.heatmap(pivot, cmap="YlGnBu", annot=True, fmt=".2f")
    plt.title("Entrepreneur ↔ Investor Similarity Heatmap")
    return plt.gcf() # Return the figure object

def plot_network(df_matches):
    G = nx.Graph()
    for _, row in df_matches.iterrows():
        e = row["entrepreneur"]
        i = row["investor_name"]
        score = row["similarity"]
        if score > 0:
            G.add_edge(e, i, weight=score)

    pos = nx.spring_layout(G, seed=42)
    plt.figure(figsize=(10, 7))
    nx.draw(G, pos, with_labels=True, node_size=1200, font_size=8,
            node_color="lightblue", edge_color="gray")
    plt.title("Entrepreneur-Investor Match Network")
    return plt.gcf() # Return the figure object
