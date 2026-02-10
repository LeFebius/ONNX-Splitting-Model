import networkx as nx
import numpy as np
import math
import onnx

def entropy_based_weight_transfer(graph):
    """
    Trasferisce i pesi dai nodi agli archi utilizzando una distribuzione basata sull'entropia.
    
    Args:
        graph: Un grafo NetworkX con pesi sui nodi
        
    Returns:
        Un nuovo grafo con pesi sugli archi
    """
    # Crea una copia del grafo per non modificare l'originale
    new_graph = graph.copy()
    
    # Inizializza tutti gli archi con peso 0
    for edge in new_graph.edges():
        new_graph.edges[edge]['weight'] = 0.0
    
    # Dizionario per tenere traccia della distribuzione dei pesi
    edge_weights = {}
       
    # Per ogni nodo nel grafo
    for node in graph.nodes():
        print("\n--------------")
        print("Node: ", node)

        if 'weight' not in graph.nodes[node]:
            print(f"Nodo {node} non ha un peso assegnato. Uso il valore di default 1.0")
            node_weight = 1.0
        else:
            node_weight = graph.nodes[node]['weight']
            
        print("Node weight: ", node_weight)
        # Ottieni gli archi in entrata e in uscita
        in_edges = list(graph.in_edges(node))
        out_edges = list(graph.out_edges(node))

        print("In edges: ", in_edges)
        print("Out edges:", out_edges)
        
        total_edges = len(in_edges) + len(out_edges)
        
        if total_edges == 0:
            continue  # Nodo isolato, salta
            
        in_weight = node_weight * (len(in_edges) / total_edges) if total_edges > 0 else 0
        out_weight = node_weight * (len(out_edges) / total_edges) if total_edges > 0 else 0
        
        print("In weight: ", in_weight)
        print("Out weight:", out_weight)
        
        
        # Se c'è un solo arco in entrata, trasferisci tutto il peso in_weight a quell'arco
        if len(in_edges) == 1:
            # Un solo arco in entrata riceve tutto il peso
            edge = in_edges[0]
            if edge not in edge_weights:
                edge_weights[edge] = 0
            edge_weights[edge] += in_weight
            print("Only one in edge")
        
        # Se ci sono più archi in entrata, usa la distribuzione basata sull'entropia
        elif len(in_edges) > 1:
            print("More than one in edge")

            # Calcola l'entropia inversa per ogni nodo di origine degli archi in entrata
            source_nodes = [edge[0] for edge in in_edges]
            degrees = [graph.degree(source) for source in source_nodes]
            
            # Calcola l'inverso dell'entropia: meno connessioni ha un nodo, più alto sarà il valore
            inverse_entropy = [1 / (1 + math.log(degree)) if degree > 1 else 1.0 for degree in degrees]
            
            # Normalizza per ottenere coefficienti che sommano a 1
            total_inverse_entropy = sum(inverse_entropy)
            if total_inverse_entropy > 0:
                coefficients = [ie / total_inverse_entropy for ie in inverse_entropy]
            else:
                coefficients = [1.0 / len(in_edges)] * len(in_edges)
            
            # Assegna i pesi agli archi in base ai coefficienti
            for i, edge in enumerate(in_edges):
                if edge not in edge_weights:
                    edge_weights[edge] = 0
                edge_weights[edge] += in_weight * coefficients[i]
        
        # Procedura simile per gli archi in uscita
        if len(out_edges) == 1:
            edge = out_edges[0]
            if edge not in edge_weights:
                    edge_weights[edge] = 0
            edge_weights[edge] += out_weight
            print("Only one out edge")

        elif len(out_edges) > 1:
            print("More than one out edge")
            # Calcola l'entropia inversa per ogni nodo di destinazione degli archi in uscita
            target_nodes = [edge[1] for edge in out_edges]
            degrees = [graph.degree(target) for target in target_nodes]
            
            # Calcola l'inverso dell'entropia
            inverse_entropy = [1 / (1 + math.log(degree)) if degree > 1 else 1.0 for degree in degrees]
            
            # Normalizza
            total_inverse_entropy = sum(inverse_entropy)
            if total_inverse_entropy > 0:
                coefficients = [ie / total_inverse_entropy for ie in inverse_entropy]
            else:
                coefficients = [1.0 / len(out_edges)] * len(out_edges)
            
            # Assegna i pesi
            for i, edge in enumerate(out_edges):
                if edge not in edge_weights:
                    edge_weights[edge] = 0
                edge_weights[edge] += out_weight * coefficients[i]
    
        print("------------------")
    
    # Assegna i pesi finali agli archi
    for edge, weight in edge_weights.items():
        new_graph.edges[edge]['weight'] = weight
    
    return new_graph

# # Esempio di utilizzo
# def create_example_graph():
#     G = nx.DiGraph()
    
#     # Aggiungi nodi con pesi
#     G.add_node('A', weight=100)
#     G.add_node('B', weight=100)
#     G.add_node('C', weight=100)
#     G.add_node('D', weight=100)
    
#     # Aggiungi archi (senza pesi iniziali)
#     G.add_edge('A', 'B')
#     G.add_edge('A', 'C')
#     G.add_edge('B', 'C')
#     G.add_edge('B', 'D')
#     G.add_edge('C', 'D')
    
#     return G

def main():
    # Crea un grafo di esempio
    # G = create_example_graph()
    
    #Caricare il modello ONNX
    model_path = "simple_dnn.onnx"
    G = onnx.load(model_path)

    print("Grafo originale:")
    for node in G.nodes():
        print(f"Nodo {node}: peso {G.nodes[node]['weight']}")
    
    # Applica il trasferimento dei pesi basato sull'entropia
    G_weighted = entropy_based_weight_transfer(G)
    
    print("\nGrafo con pesi trasferiti agli archi:")
    for edge in G_weighted.edges():
        print(f"Arco {edge}: peso {G_weighted.edges[edge]['weight']:.2f}")
    
    # Verifica: la somma dei pesi degli archi dovrebbe essere uguale alla somma dei pesi dei nodi
    node_weight_sum = sum(G.nodes[node]['weight'] for node in G.nodes())
    edge_weight_sum = sum(G_weighted.edges[edge]['weight'] for edge in G_weighted.edges())
    
    print(f"\nSomma dei pesi dei nodi: {node_weight_sum}")
    print(f"Somma dei pesi degli archi: {edge_weight_sum:.2f}")

if __name__ == "__main__":
    main()

# #Caricare il modello ONNX
# model_path = "simple_dnn.onnx"
# onnx_model = onnx.load(model_path)

# # Estrarre il grafo del modello
# graph = onnx_model.graph
# onnx_weights = graph.initializer  
# # print(onnx_weights)

# transfer_node_weights_to_edges(graph)



