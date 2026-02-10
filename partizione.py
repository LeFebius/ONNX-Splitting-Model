import igraph as ig
import leidenalg as la
import matplotlib.pyplot as plt
import pandas as pd
import networkx as nx
from node_simplifier import simplify_edges_dataframe

# Carica il file edges.csv
edges_df = pd.read_csv("edges.csv")

# AGGIUNTA: Semplifica i nomi (solo 2 righe!)
edges_df, node_mapping = simplify_edges_dataframe(edges_df)


# Crea il grafo in iGraph (resto del codice IDENTICO)
G_ig = ig.Graph.TupleList(edges_df.itertuples(index=False), directed=True)

# Stampa info di debug
print(G_ig.summary())

# Applica algoritmo Leiden
partition = la.find_partition(G_ig, la.ModularityVertexPartition)

print(f"\n Partizionamento Leiden!")
print(f"   Cluster trovati: {len(partition)}")
print(f"   Modularità: {partition.modularity:.4f}")

# PARTIZIONAMENTO FISICO: Crea sottografi separati
print(f"\n⚡ Divisione fisica:")
print("=" * 40)

# Converti a NetworkX per manipolazione più facile
G_nx = nx.from_pandas_edgelist(edges_df, source='source', target='target', 
                               edge_attr='weight', create_using=nx.DiGraph())

subgraphs = []
inter_cluster_edges = []

for i, cluster in enumerate(partition):
    print(f"\n CLUSTER {i+1}:")
    
    # Ottieni nomi dei nodi nel cluster (ora già semplificati!)
    cluster_nodes = [G_ig.vs[node_idx]["name"] for node_idx in cluster]
    print(f"   Nodi: {cluster_nodes}")
    
    # Crea sottografo per questo cluster
    subgraph = G_nx.subgraph(cluster_nodes).copy()
    
    print(f"   Sottografo: {len(subgraph.nodes())} nodi, {len(subgraph.edges())} archi")
    
    # Salva il sottografo
    subgraphs.append({
        'cluster_id': i+1,
        'nodes': cluster_nodes,
        'graph': subgraph
    })
    
    # Salva sottografo come file CSV separato
    if len(subgraph.edges()) > 0:
        cluster_edges = []
        for source, target, data in subgraph.edges(data=True):
            cluster_edges.append({
                'source': source,
                'target': target,
                'weight': data.get('weight', 0)
            })
        
        cluster_df = pd.DataFrame(cluster_edges)
        cluster_file = f"cluster_{i+1}_edges.csv"
        cluster_df.to_csv(cluster_file, index=False)
        print(f"Salvato: {cluster_file}")
    else:
        print(f"Cluster senza archi interni")

# Trova archi tra cluster diversi
print(f"\n ARCHI TRA CLUSTER:")
for source, target, data in G_nx.edges(data=True):
    source_cluster = None
    target_cluster = None
    
    # Trova a quale cluster appartengono source e target
    for i, cluster in enumerate(partition):
        cluster_nodes = [G_ig.vs[node_idx]["name"] for node_idx in cluster]
        if source in cluster_nodes:
            source_cluster = i+1
        if target in cluster_nodes:
            target_cluster = i+1
    
    # Se sono in cluster diversi
    if source_cluster != target_cluster and source_cluster and target_cluster:
        inter_cluster_edges.append({
            'source': source,
            'target': target,
            'weight': data.get('weight', 0),
            'source_cluster': source_cluster,
            'target_cluster': target_cluster
        })
        print(f"   {source} (C{source_cluster}) → {target} (C{target_cluster}) [peso: {data.get('weight', 0)}]")

# Salva archi inter-cluster
if inter_cluster_edges:
    inter_df = pd.DataFrame(inter_cluster_edges)
    inter_df.to_csv("inter_cluster_edges.csv", index=False)
    print(f"\n Archi inter-cluster salvati: inter_cluster_edges.csv")

# VISUALIZZAZIONE 
print(f"\n Creando visualizzazione")
fig, ax = plt.subplots(figsize=(12, 10))  # Figure più grande

colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', '#98D8C8', 
          '#F7DC6F', '#BB8FCE', '#85C1E9', '#F8C471', '#82E0AA']

# Crea layout per poter posizionare le etichette dei pesi
layout = G_ig.layout_kamada_kawai()

# Plot del grafo con i parametri necessari
ig.plot(partition, 
        target=ax,
        layout=layout,                     # Usa layout salvato
        vertex_size=70,                    # Dimensione nodi
        vertex_color=[colors[i % len(colors)] for i in partition.membership],
        vertex_label=[G_ig.vs[i]["name"] for i in range(G_ig.vcount())],
        vertex_label_size=8,              # Dimensione testo
        vertex_label_color='black',        # Testo NERO 
        vertex_label_family='Arial',       # Font 
        vertex_frame_color='white',        # Bordo bianco
        vertex_frame_width=3,              # Bordo più spesso
        edge_width=2.5,                    # Archi più spessi
        edge_arrow_size=15,                # Frecce 
        edge_color='#2C3E50',
        margin=20)                         # Margini più grandi

# AGGIUNTA: Disegna i pesi sugli archi
edge_weights = {}
for source, target, data in G_nx.edges(data=True):
    weight = data.get('weight', 0)
    if weight > 0:  # Solo pesi significativi
        edge_weights[(source, target)] = weight

if edge_weights:
    print(f"Aggiungendo pesi sugli archi...")
    # Per ogni arco con peso, disegna l'etichetta
    for i, edge in enumerate(G_ig.es):
        source_name = G_ig.vs[edge.source]["name"] 
        target_name = G_ig.vs[edge.target]["name"]
        weight = edge_weights.get((source_name, target_name), 0)
        
        if weight > 0:  # Solo se c'è un peso
            source_pos = layout[edge.source]
            target_pos = layout[edge.target] 
            mid_x = (source_pos[0] + target_pos[0]) / 2
            mid_y = (source_pos[1] + target_pos[1]) / 2
            
            ax.text(mid_x, mid_y, str(int(weight)), 
                   fontsize=9, ha='center', va='center', fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8, edgecolor='black'))

#plt.title(f'Grafo Partizionato - {len(partition)} Cluster \nModularità: {partition.modularity:.3f}', 
          #fontsize=18, fontweight='bold', pad=20)

# Legenda migliorata
legend_elements = []
for i in range(len(partition)):
    cluster_size = len(partition[i])
    color = colors[i % len(colors)]
    cluster_nodes = [G_ig.vs[node_idx]["name"] for node_idx in partition[i]]
    legend_elements.append(plt.Line2D([0], [0], marker='o', color='w',
                                    markerfacecolor=color, markersize=15,
                                    markeredgecolor='white', markeredgewidth=2,
                                    label=f'Cluster {i+1} ({cluster_size} nodi): {", ".join(cluster_nodes[:3])}{"..." if len(cluster_nodes) > 3 else ""}'))

plt.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=12)

# Aggiusta layout per evitare sovrapposizioni
plt.tight_layout()
plt.subplots_adjust(right=0.75)  # Lascia spazio per la legenda

# Salva con alta risoluzione
plt.savefig("grafo_partizionato.png", dpi=150, bbox_inches='tight', 
            facecolor='white', edgecolor='none')
plt.show()

# Statistiche finali
print(f"\n RISULTATO:")
print("=" * 25)
print(f"Diviso in: {len(partition)} sottografi")
for i, sg in enumerate(subgraphs):
    print(f"  Cluster {sg['cluster_id']}: {len(sg['nodes'])} nodi, {len(sg['graph'].edges())} archi")
    print(f"     Nodi: {sg['nodes']}")
print(f"Archi inter-cluster: {len(inter_cluster_edges)}")

print(f"\nPartizionamento completato!")
print(f" File generati:")
for i in range(len(partition)):
    print(f"   - cluster_{i+1}_edges.csv")
if inter_cluster_edges:
    print(f"   - inter_cluster_edges.csv")
print(f"   - node_mapping.csv")
print(f"   - grafo_partizionato.png")