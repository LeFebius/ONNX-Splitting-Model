import onnx
import numpy as np
import json
import os
from onnx import helper, numpy_helper, TensorProto
import networkx as nx
from typing import Dict, List, Tuple, Optional
from graph_visualizer import GraphVisualizer

class ONNXGraphWeightTransfer:
    """
    Applico la stessa logica di GraphWeightTransfer (newNetworkX.py) 
    """
    
    def __init__(self, model_path: str):
        """
         carico un modello ONNX.
        """
        # Carica il modello ONNX
        self.original_model = onnx.load(model_path)
        
        # Crea i grafi NetworkX (come in newNetworkX.py)
        self.original_graph = nx.DiGraph()
        self.transformed_graph = nx.DiGraph()
        
        # Mantiene traccia delle trasformazioni
        self.transformations = {}
        
        # Conteggio casi
        self.case_counts = {f"Caso {i}": 0 for i in range(1, 7)}
        self.case_counts["Altri"] = 0
        
        # Mappa tra nodi ONNX e nodi NetworkX
        self.onnx_to_nx = {}
        self.nx_to_onnx = {}
        
        # Istanza del visualizzatore
        self.visualizer = GraphVisualizer()
        
        # Costruisci il grafo NetworkX dal modello ONNX
        self._build_networkx_graph()
    
    def _build_networkx_graph(self):
        """Costruisce il grafo NetworkX dal modello ONNX."""
        # Mappa tensore -> nodo produttore
        tensor_to_producer = {}
        for node in self.original_model.graph.node:
            node_name = node.name if node.name else f"{node.op_type}_{id(node)}"
            
            # Salva mapping
            self.onnx_to_nx[id(node)] = node_name
            self.nx_to_onnx[node_name] = node
            
            # Registra outputs
            for output in node.output:
                tensor_to_producer[output] = node_name
        
        # Mappa tensore -> nodi consumatori
        tensor_to_consumers = {}
        for node in self.original_model.graph.node:
            node_name = node.name if node.name else f"{node.op_type}_{id(node)}"
            for input_tensor in node.input:
                if input_tensor not in tensor_to_consumers:
                    tensor_to_consumers[input_tensor] = []
                tensor_to_consumers[input_tensor].append(node_name)
        
        # Aggiungi nodi al grafo originale con peso stimato
        for node in self.original_model.graph.node:
            node_name = node.name if node.name else f"{node.op_type}_{id(node)}"
            weight = self._estimate_node_weight(node)
            self.original_graph.add_node(node_name, weight=weight, onnx_node=node)
        
        # Aggiungi archi
        for node in self.original_model.graph.node:
            node_name = node.name if node.name else f"{node.op_type}_{id(node)}"
            
            # Per ogni output di questo nodo
            for output_tensor in node.output:
                if output_tensor in tensor_to_consumers:
                    # Aggiungi un arco verso ogni consumatore
                    for consumer_name in tensor_to_consumers[output_tensor]:
                        self.original_graph.add_edge(node_name, consumer_name, 
                                                   tensor=output_tensor)
    
    def _estimate_node_weight(self, node) -> float:
        """
        Stima il peso computazionale di un nodo ONNX.
        """
        weights = {
            'Conv': 100.0,
            'MatMul': 100.0,
            'Gemm': 100.0,
            'BatchNormalization': 50.0,
            'Relu': 10.0,
            'MaxPool': 20.0,
            'Add': 10.0,
            'Mul': 10.0,
            'Concat': 5.0,
            'Reshape': 5.0,
            'Transpose': 5.0
        }
        
        return weights.get(node.op_type, 10.0)
    
    def identify_case(self, node):
        """
        Identifica a quale caso appartiene un nodo (seguendo esattamente newNetworkX.py).
        """
        in_edges = list(self.original_graph.in_edges(node))
        out_edges = list(self.original_graph.out_edges(node))
        in_count = len(in_edges)
        out_count = len(out_edges)
        
        # Caso 1: qualsiasi numero di input, 1 output
        if out_count == 1:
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
        
        # Altri casi
        else:
            return "Altri"
    
    def transfer_weight(self, node, case):
        """
        Trasforma un nodo in base al suo caso (seguendo esattamente newNetworkX.py).
        """
        node_data = dict(self.original_graph.nodes[node])
        node_weight = node_data.get('weight', 0.0)
        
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
            # Caso 1: Nodo con 1 output - peso va all'arco uscente
            node_data_copy = node_data.copy()
            node_data_copy['weight'] = 0.0
            self.transformed_graph.add_node(node, **node_data_copy)  # Nodo con peso 0
            
            # Aggiungi archi entranti senza peso
            for source, _ in in_edges:
                if self.transformed_graph.get_edge_data(source, node) is not None and 'weight' in self.transformed_graph.get_edge_data(source, node).keys():
                    continue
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
                if self.transformed_graph.get_edge_data(node, target) is not None and 'weight' in self.transformed_graph.get_edge_data(node, target).keys():
                    continue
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
                if self.transformed_graph.get_edge_data(node, target) is not None and 'weight' in self.transformed_graph.get_edge_data(node, target).keys():
                    continue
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
                if self.transformed_graph.get_edge_data(source, dummy_in) is not None and 'weight' in self.transformed_graph.get_edge_data(source, dummy_in).keys():
                    continue
                self.transformed_graph.add_edge(source, dummy_in, weight=0.0)
            
            # Arco pesato tra i nodi fittizi
            self.transformed_graph.add_edge(dummy_in, dummy_out, weight=node_weight)
            
            # Collega secondo nodo fittizio ai target
            for _, target in out_edges:
                if self.transformed_graph.get_edge_data(dummy_out, target) is not None and 'weight' in self.transformed_graph.get_edge_data(dummy_out, target).keys():
                    continue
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
                if self.transformed_graph.get_edge_data(source, node) is not None and 'weight' in self.transformed_graph.get_edge_data(source, node).keys():
                    continue
                self.transformed_graph.add_edge(source, node, weight=0.0)
            
            # Aggiungi arco pesato tra nodo originale e dummy
            self.transformed_graph.add_edge(node, dummy_node, weight=node_weight)
            
            self.transformations[node]["dummy_nodes"] = [dummy_node]
            self.transformations[node]["description"] = "Nodo fittizio aggiunto dopo, peso sull'arco di collegamento"
        
        else:  # Altri casi
            # Copia semplicemente il nodo e gli archi senza modifiche
            self.transformed_graph.add_node(node, **node_data)
            for source, _ in in_edges:
                if self.transformed_graph.get_edge_data(source, node) is not None and 'weight' in self.transformed_graph.get_edge_data(source, node).keys():
                    continue
            self.transformed_graph.add_edge(source, node, weight=0.0)
            for _, target in out_edges:
                if self.transformed_graph.get_edge_data(node, target) is not None and 'weight' in self.transformed_graph.get_edge_data(node, target).keys():
                    continue
            self.transformed_graph.add_edge(node, target, weight=0.0)
            
            self.transformations[node]["description"] = "Nessuna trasformazione applicata"
    
    def process_graph(self):
        """
        Processa il grafo originale (seguendo esattamente newNetworkX.py).
        """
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
    
    def visualize_graphs(self, filename_prefix="onnx_graph"):
        """
        Visualizza i grafi usando il modulo GraphVisualizer.
        """
        return self.visualizer.visualize_transformation_graphs(
            original_graph=self.original_graph,
            transformed_graph=self.transformed_graph,
            case_counts=self.case_counts,
            identify_case_func=self.identify_case,
            nx_to_onnx=self.nx_to_onnx,
            filename_prefix=filename_prefix
        )
    
    def save_results(self, filename="onnx_transformation_results.json"):
        """
        Salva i risultati delle trasformazioni in formato JSON.
        """
        results = {
            "original_graph": {
                "nodes": len(self.original_graph.nodes()),
                "edges": len(self.original_graph.edges()),
                "total_weight": sum(data.get('weight', 0) 
                                  for _, data in self.original_graph.nodes(data=True))
            },
            "transformed_graph": {
                "nodes": len(self.transformed_graph.nodes()),
                "edges": len(self.transformed_graph.edges()),
                "total_node_weight": sum(data.get('weight', 0) 
                                       for _, data in self.transformed_graph.nodes(data=True)),
                "total_edge_weight": sum(data.get('weight', 0) 
                                       for _, _, data in self.transformed_graph.edges(data=True))
            },
            "case_counts": self.case_counts,
            "transformations": self.transformations
        }
        
        with open(filename, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\nRisultati salvati in {filename}")


# Codice per eseguire direttamente la classe se il file viene eseguito come script
if __name__ == "__main__":
    import sys
    
    # Verifica se è stato fornito un file ONNX come argomento
    if len(sys.argv) > 1:
        model_path = sys.argv[1]
        print(f"Caricamento del modello ONNX: {model_path}")
        
        try:
            # Crea l'istanza e processa il grafo
            gwt = ONNXGraphWeightTransfer(model_path)
            gwt.process_graph()
            
            # Genera visualizzazioni e salva risultati
            output_prefix = os.path.splitext(os.path.basename(model_path))[0]
            gwt.visualize_graphs(output_prefix)
            gwt.save_results(f"{output_prefix}_results.json")
            
            print(f"\nProcesso completato con successo per {model_path}")
            
        except Exception as e:
            print(f"Errore durante l'elaborazione del modello: {e}")
            import traceback
            traceback.print_exc()
    else:
        print("Utilizzo: python onnx_networkx.py <file_modello.onnx>")
        print("  Questo script analizza un modello ONNX e applica l'algoritmo di trasferimento dei pesi.")
        print("  Genera visualizzazioni del grafo originale e trasformato e salva i risultati in JSON.")
        print("\nEsempio: python onnx_networkx.py custom_model.onnx")