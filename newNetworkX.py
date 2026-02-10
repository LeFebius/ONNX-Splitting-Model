import networkx as nx
import matplotlib.pyplot as plt
import json
import numpy as np
from graph_visualizer import GraphVisualizer

class GraphWeightTransfer:
    """
    Classe per costruire grafi e implementare il trasferimento dei pesi dai nodi agli archi
    utilizzando NetworkX.
    """
    
    def __init__(self):
        # Grafo originale
        self.original_graph = nx.DiGraph()
        # Grafo trasformato con pesi sugli archi
        self.transformed_graph = nx.DiGraph()
        # Mantiene traccia delle trasformazioni
        self.transformations = {}
        # Conteggio casi
        self.case_counts = {f"Caso {i}": 0 for i in range(1, 7)}
        self.case_counts["Altri"] = 0
        
        # Istanza del visualizzatore
        self.visualizer = GraphVisualizer()
    
    def add_node(self, node_id, weight=10.0, attributes=None):
        """Aggiunge un nodo al grafo trasformato."""
        if attributes is None:
            attributes = {}
        
        attributes['weight'] = weight
        self.original_graph.add_node(node_id, **attributes)
        print(f"Aggiunto nodo {node_id} con peso {weight}")
        return node_id
    
    def add_edge(self, source, target, attributes=None):
        """Aggiunge un arco al grafo trasformato."""
        if attributes is None:
            attributes = {}
        
        self.original_graph.add_edge(source, target, **attributes)
        print(f"Aggiunto arco da {source} a {target}")
    
    def identify_case(self, node):
        """Identifica a quale caso appartiene un nodo, in base alle sue connessioni."""
        in_edges = list(self.original_graph.in_edges(node))
        out_edges = list(self.original_graph.out_edges(node))
        in_count = len(in_edges)
        out_count = len(out_edges)
        
        # Caso 1 (parte 1): 0 input, 1 output
        if in_count == 0 and out_count == 1:
            return "Caso 1"
        
        # Caso 1 (parte 2): 1 input, 1 output
        elif in_count == 1 and out_count == 1:
            return "Caso 1"
        
        # Caso 1 (parte 3): N input, 1 output
        elif in_count > 1 and out_count == 1:
            return "Caso 1"
        
        # Caso 2: 1 input, N output (N > 1)
        elif in_count == 1 and out_count > 1:
            return "Caso 2"
        
        # Caso 3: 0 input, N output (N > 1)
        elif in_count == 0 and out_count > 1:
            return "Caso 3"
        
        # Caso 4: N input, M output (N > 1, M > 1)
        elif in_count > 1 and out_count > 1:
            return "Caso 4"
        
        # Caso 5: 1 input, 0 output
        elif in_count == 1 and out_count == 0:
            return "Caso 5"
        
        # Caso 6: N input, 0 output (N > 1)
        elif in_count > 1 and out_count == 0:
            return "Caso 6"
        
        # Altri casi non specificati
        else:
            return "Altri"
    
    def transfer_weight(self, node, case):
        """Trasforma un nodo in base al suo caso, trasferendo il peso agli archi."""
        node_data = dict(self.original_graph.nodes[node])
        node_weight = node_data.get('weight', 10.0)
        
        # Ottieni input e output del nodo
        in_edges = list(self.original_graph.in_edges(node))
        out_edges = list(self.original_graph.out_edges(node))
        
        # Aggiungi alla trasformazione
        self.transformations[node] = {
            "case": case,
            "original_weight": node_weight,
            "in_edges": len(in_edges),
            "out_edges": len(out_edges)
        }
        
        # Metodi di trasformazione per ciascun caso
        if case == "Caso 1":
            # Caso 1  Nodo con 1 output - peso va all'arco uscente
            node_data_copy = node_data.copy()
            node_data_copy['weight'] = 0.0
            self.transformed_graph.add_node(node, **node_data_copy)  # Nodo con peso 0
            
            # Aggiungi archi entranti senza peso
            for source, _ in in_edges:
                self.transformed_graph.add_edge(source, node, weight=0.0)
            
            # Aggiungi arco uscente con tutto il peso
            for _, target in out_edges:
                self.transformed_graph.add_edge(node, target, weight=node_weight)
            
            self.transformations[node]["description"] = "Peso trasferito all'arco uscente"
        
        elif case == "Caso 2":
            # Caso 2: 1 input, N output - peso va all'arco entrante
            source, _ = in_edges[0]
            
            node_data_copy = node_data.copy()
            node_data_copy['weight'] = 0.0
            self.transformed_graph.add_node(node, **node_data_copy)  # Nodo con peso 0
            
            # Arco entrante con peso
            self.transformed_graph.add_edge(source, node, weight=node_weight)
            
            # Archi uscenti senza peso
            for _, target in out_edges:
                self.transformed_graph.add_edge(node, target, weight=0.0)
            
            self.transformations[node]["description"] = "Peso trasferito all'arco entrante"
        
        elif case == "Caso 3":
            # Caso 3: 0 input, N output - aggiungi nodo fittizio prima
            dummy_node = f"{node}_pre"
            
            # Aggiungi nodo originale con peso 0
            node_data_copy = node_data.copy()
            node_data_copy['weight'] = 0.0
            self.transformed_graph.add_node(node, **node_data_copy)
            
            # Aggiungi nodo fittizio prima
            self.transformed_graph.add_node(dummy_node, weight=0.0)
            
            # Aggiungi arco pesato tra dummy e nodo originale
            self.transformed_graph.add_edge(dummy_node, node, weight=node_weight)
            
            # Aggiungi archi uscenti senza peso
            for _, target in out_edges:
                self.transformed_graph.add_edge(node, target, weight=0.0)
            
            self.transformations[node]["dummy_nodes"] = [dummy_node]
            self.transformations[node]["description"] = "Nodo fittizio aggiunto prima, peso sull'arco di collegamento"
        
        elif case == "Caso 4":
            # Caso 4: N input, M output - dividi il nodo in due
            dummy_in = f"{node}_in"
            dummy_out = f"{node}_out"
            
            # Crea nodi fittizi
            self.transformed_graph.add_node(dummy_in, weight=0.0)
            self.transformed_graph.add_node(dummy_out, weight=0.0)
            
            # Collega sorgenti al primo nodo fittizio
            for source, _ in in_edges:
                self.transformed_graph.add_edge(source, dummy_in, weight=0.0)
            
            # Arco pesato tra i nodi fittizi
            self.transformed_graph.add_edge(dummy_in, dummy_out, weight=node_weight)
            
            # Collega secondo nodo fittizio ai target
            for _, target in out_edges:
                self.transformed_graph.add_edge(dummy_out, target, weight=0.0)
            
            self.transformations[node]["dummy_nodes"] = [dummy_in, dummy_out]
            self.transformations[node]["description"] = "Nodo diviso in due, peso sull'arco di collegamento"
        
        elif case == "Caso 5":
            # Caso 5: 1 input, 0 output - peso va all'arco entrante
            source, _ = in_edges[0]
            
            node_data_copy = node_data.copy()
            node_data_copy['weight'] = 0.0
            self.transformed_graph.add_node(node, **node_data_copy)  # Nodo con peso 0
            
            # Arco entrante con peso
            self.transformed_graph.add_edge(source, node, weight=node_weight)
            
            self.transformations[node]["description"] = "Peso trasferito all'arco entrante"
        
        elif case == "Caso 6":
            # Caso 6: N input, 0 output - aggiungi nodo fittizio dopo
            dummy_node = f"{node}_post"
            
            # Aggiungi nodo originale con peso 0
            node_data_copy = node_data.copy()
            node_data_copy['weight'] = 0.0
            self.transformed_graph.add_node(node, **node_data_copy)
            
            # Aggiungi nodo fittizio dopo
            self.transformed_graph.add_node(dummy_node, weight=0.0)
            
            # Aggiungi archi entranti senza peso
            for source, _ in in_edges:
                self.transformed_graph.add_edge(source, node, weight=0.0)
            
            # Aggiungi arco pesato tra nodo originale e dummy
            self.transformed_graph.add_edge(node, dummy_node, weight=node_weight)
            
            self.transformations[node]["dummy_nodes"] = [dummy_node]
            self.transformations[node]["description"] = "Nodo fittizio aggiunto dopo, peso sull'arco di collegamento"
        
        else:  # Altri casi
            # Copia semplicemente il nodo e gli archi senza modifiche
            self.transformed_graph.add_node(node, **node_data)
            for source, _ in in_edges:
                self.transformed_graph.add_edge(source, node, weight=0.0)
            for _, target in out_edges:
                self.transformed_graph.add_edge(node, target, weight=0.0)
            
            self.transformations[node]["description"] = "Nessuna trasformazione applicata"
    
    def process_graph(self):
        """Processa il grafo originale, trasferendo i pesi dai nodi agli archi."""
        print("\nAnalisi del grafo e identificazione dei casi...")
        
        # Resetta il grafo trasformato e le trasformazioni
        self.transformed_graph = nx.DiGraph()
        self.transformations = {}
        self.case_counts = {f"Caso {i}": 0 for i in range(1, 7)}
        self.case_counts["Altri"] = 0
        
        # Identifica il caso per ogni nodo
        node_cases = {}
        for node in self.original_graph.nodes():
            case = self.identify_case(node)
            node_cases[node] = case
            self.case_counts[case] += 1
            print(f"Nodo {node}: {case}")
        
        # Trasforma ogni nodo in base al suo caso
        print("\nTrasferimento dei pesi dai nodi agli archi...")
        for node, case in node_cases.items():
            self.transfer_weight(node, case)
        
        # Statistiche
        print("\nStatistiche delle trasformazioni:")
        for case, count in self.case_counts.items():
            if count > 0:
                print(f"  {case}: {count} nodi")
        
        return self.transformed_graph, self.transformations
    
    def visualize_graphs(self, filename_prefix="graph"):
        """
        Visualizza i grafi usando il modulo GraphVisualizer migliorato.
        """
        return self.visualizer.visualize_transformation_graphs(
            original_graph=self.original_graph,
            transformed_graph=self.transformed_graph,
            case_counts=self.case_counts,
            identify_case_func=self.identify_case,
            filename_prefix=filename_prefix
        )
    
    def visualize_graphs_old(self, filename_prefix="graph"):
        """Visualizza i grafi originale e trasformato (versione originale)."""
        # Dimensioni delle figure
        plt.figure(figsize=(14, 10))
        
        # Grafo originale
        plt.subplot(1, 2, 1)
        pos_original = nx.spring_layout(self.original_graph, seed=42)
        
        # Colori dei nodi in base al peso
        node_weights = [self.original_graph.nodes[n].get('weight', 0) for n in self.original_graph.nodes()]
        max_weight = max(node_weights) if node_weights else 1.0
        node_colors = [w/max_weight for w in node_weights]
        
        # Visualizza i nodi con dimensione proporzionale al peso
        nx.draw(self.original_graph, pos_original, with_labels=True,
                node_color=node_colors, node_size=[w*300 for w in node_weights],
                cmap=plt.cm.Blues, arrows=True, edge_color='gray')
        plt.title("Grafo Originale (Peso sui Nodi)")
        
        # Grafo trasformato
        plt.subplot(1, 2, 2)
        pos_transformed = nx.spring_layout(self.transformed_graph, seed=42)
        
        # Pesi dei nodi nel grafo trasformato (dovrebbero essere quasi tutti 0)
        transformed_node_weights = [self.transformed_graph.nodes[n].get('weight', 0) for n in self.transformed_graph.nodes()]
        
        # Pesi degli archi
        edge_weights = [self.transformed_graph.edges[e].get('weight', 0) for e in self.transformed_graph.edges()]
        max_edge_weight = max(edge_weights) if edge_weights else 1.0
        
        # Normalizza i pesi degli archi per la visualizzazione
        if max_edge_weight > 0:
            normalized_edge_weights = [w/max_edge_weight * 5 for w in edge_weights]
        else:
            normalized_edge_weights = [0.5 for _ in edge_weights]
        
        # Visualizza i nodi e gli archi con width proporzionale al peso
        nx.draw(self.transformed_graph, pos_transformed, with_labels=True,
                node_color='lightgray', node_size=300,
                width=normalized_edge_weights,
                edge_color=edge_weights, edge_cmap=plt.cm.Blues,
                arrows=True)
        plt.title("Grafo Trasformato (Peso sugli Archi)")
        
        plt.tight_layout()
        plt.savefig(f"{filename_prefix}_visualization.png")
        plt.close()
        
        print(f"\nVisualizzazione salvata in {filename_prefix}_visualization.png")
    
    def save_results(self, filename="graph_transformation_results.json"):
        """Salva i risultati delle trasformazioni in formato JSON."""
        results = {
            "original_graph": {
                "nodes": len(self.original_graph.nodes()),
                "edges": len(self.original_graph.edges()),
                "total_weight": sum(data.get('weight', 0) for _, data in self.original_graph.nodes(data=True))
            },
            "transformed_graph": {
                "nodes": len(self.transformed_graph.nodes()),
                "edges": len(self.transformed_graph.edges()),
                "total_node_weight": sum(data.get('weight', 0) for _, data in self.transformed_graph.nodes(data=True)),
                "total_edge_weight": sum(data.get('weight', 0) for _, _, data in self.transformed_graph.edges(data=True))
            },
            "case_counts": self.case_counts,
            "transformations": self.transformations
        }
        
        with open(filename, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\nRisultati salvati in {filename}")

def create_simple_example():
    """Crea un grafo di esempio più semplice che mostra tutti i casi."""
    gwt = GraphWeightTransfer()
    
    # Caso 1a: 0 input, 1 output
    a = gwt.add_node("A", weight=100)
    b = gwt.add_node("B", weight=80)
    gwt.add_edge(a, b)
    
    # Caso 1b: 1 input, 1 output
    c = gwt.add_node("C", weight=90)
    gwt.add_edge(b, c)
    
    # Caso 1c: N input, 1 output
    d = gwt.add_node("D", weight=70)
    e = gwt.add_node("E", weight=120)
    gwt.add_edge(c, e)
    gwt.add_edge(d, e)
    
    # Caso 2: 1 input, N output
    f = gwt.add_node("F", weight=110)
    g = gwt.add_node("G", weight=60)
    h = gwt.add_node("H", weight=50)
    gwt.add_edge(e, f)
    gwt.add_edge(f, g)
    gwt.add_edge(f, h)
    
    # Caso 3: 0 input, N output
    i = gwt.add_node("I", weight=130)
    j = gwt.add_node("J", weight=40)
    k = gwt.add_node("K", weight=30)
    gwt.add_edge(i, j)
    gwt.add_edge(i, k)
    
    # Caso 4: N input, N output
    l = gwt.add_node("L", weight=150)
    gwt.add_edge(g, l)
    gwt.add_edge(h, l)
    gwt.add_edge(j, l)
    m = gwt.add_node("M", weight=60)
    n = gwt.add_node("N", weight=70)
    gwt.add_edge(l, m)
    gwt.add_edge(l, n)
    
    # Caso 5: 1 input, 0 output
    o = gwt.add_node("O", weight=80)
    gwt.add_edge(m, o)
    
    # Caso 6: N input, 0 output
    p = gwt.add_node("P", weight=100)
    gwt.add_edge(n, p)
    gwt.add_edge(k, p)
    
    return gwt

if __name__ == "__main__":
    # Crea il grafo di esempio
    gwt = create_simple_example()
    
    # Processa il grafo
    gwt.process_graph()
    
    # Usa la visualizzazione migliorata
    gwt.visualize_graphs("newNetworkX_improved")
    
    # Salva i risultati
    gwt.save_results("newNetworkX_results.json")
    
    print("Esempio completato e salvato.")