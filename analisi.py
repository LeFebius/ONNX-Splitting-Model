import onnx
import numpy as np
import json
import networkx as nx
import matplotlib.pyplot as plt
from onnx import numpy_helper

def analyze_graph_structure(model):
  
    # Dizionari per rappresentare la struttura del grafo
    node_inputs = {}        # Input per ciascun nodo
    node_outputs = {}       # Output per ciascun nodo
    output_to_node = {}     # Mappa dei tensori di output ai loro nodi produttori
    input_to_nodes = {}     # Mappa dei tensori di input ai nodi che li consumano
    node_weights = {}       # Pesi dei nodi
    initializers = {}       # Inizializzatori (pesi) del modello
    
    # Estrai inizializzatori
    for initializer in model.graph.initializer:
        np_array = numpy_helper.to_array(initializer)
        weight_value = np.sum(np.abs(np_array))
        initializers[initializer.name] = {
            'shape': np_array.shape,
            'weight': float(weight_value)
        }
    
    # Mappa nodi, input e output
    for i, node in enumerate(model.graph.node):
        node_name = node.name if node.name else f"{node.op_type}_{i}"
        
        # Inizializza peso del nodo
        node_weight = 0.0
        for input_tensor in node.input:
            if input_tensor in initializers:
                node_weight += initializers[input_tensor]['weight']
        
        # Se non ci sono inizializzatori, usa un peso predefinito
        if node_weight == 0:
            if node.op_type in ['Conv', 'Gemm', 'MatMul']:
                node_weight = 100.0
            else:
                node_weight = 10.0
        
        node_weights[node_name] = node_weight
        node_inputs[node_name] = list(node.input)
        node_outputs[node_name] = list(node.output)
        
        # Collega output -> nodo
        for output in node.output:
            output_to_node[output] = node_name
        
        # Collega input -> nodi
        for input_tensor in node.input:
            if input_tensor not in input_to_nodes:
                input_to_nodes[input_tensor] = []
            input_to_nodes[input_tensor].append(node_name)
    
    print(f"Analisi completata: trovati {len(node_weights)} nodi nel grafo")
    
    return {
        'node_inputs': node_inputs,
        'node_outputs': node_outputs,
        'output_to_node': output_to_node,
        'input_to_nodes': input_to_nodes,
        'node_weights': node_weights,
        'initializers': initializers
    }

def identify_node_cases(graph_info):
    """
    Identifica a quale caso appartiene ciascun nodo (A, B, C o D).
    """
    node_cases = {}
    
    node_inputs = graph_info['node_inputs']
    node_outputs = graph_info['node_outputs']
    output_to_node = graph_info['output_to_node']
    input_to_nodes = graph_info['input_to_nodes']
    
    for node_name in graph_info['node_weights'].keys():
        # Conta gli archi entranti 
        in_edges = []
        for input_tensor in node_inputs[node_name]:
            if input_tensor in output_to_node:  # Solo se proviene da un altro nodo
                source_node = output_to_node[input_tensor]
                in_edges.append((source_node, node_name, input_tensor))
        
        # Conta gli archi uscenti
        out_edges = []
        for output_tensor in node_outputs[node_name]:
            if output_tensor in input_to_nodes:
                for target_node in input_to_nodes[output_tensor]:
                    if target_node != node_name:  
                        out_edges.append((node_name, target_node, output_tensor))
        
        # Determina il tipo di caso
        if len(in_edges) == 0 and len(out_edges) >= 1:
            case = 'A'  # Caso A: Nodo iniziale
        elif (len(in_edges) == 1 and len(out_edges) == 1) or (len(in_edges) >= 2 and len(out_edges) == 1):
            case = 'B'  # Caso B: Peso va all'arco uscente
        elif len(in_edges) == 1 and len(out_edges) >= 2:
            case = 'C'  # Caso C: Peso va all'arco entrante
        elif len(in_edges) >= 2 and len(out_edges) >= 2:
            case = 'D'  # Caso D: Nodo diviso, in peso viene asseganto all'arco di mezzo, che unisce i die node
        else:
            case = 'Other'  # Altri casi
        
        node_cases[node_name] = {
            'case': case,
            'in_edges': in_edges,
            'out_edges': out_edges
        }
    
    return node_cases

def describe_transformations(graph_info, node_cases):
 
    transformations = {
        "case_descriptions": {
            "A": "Nodo iniziale (senza archi entranti): il peso viene trasferito all'arco uscente creando due nodi fittizi collegati",
            "B": "Nodo con archi entranti e un solo arco uscente: il peso viene trasferito all'arco uscente",
            "C": "Nodo con un arco entrante e più archi uscenti: il peso viene trasferito all'arco entrante",
            "D": "Nodo con più archi entranti e uscenti: il nodo viene diviso in due nodi fittizi e il peso trasferito all'arco di collegamento"
        },
        "nodes": {}
    }
    
    # Per ciascun nodo, viene descritta l'eventuale trasformazione
    for node_name, case_info in node_cases.items():
        case_type = case_info['case']
        weight = graph_info['node_weights'][node_name]
        
        if case_type == 'A':
            description = f"Caso A: Creare due nodi fittizi '{node_name}_part1' e '{node_name}_part2' collegati da un arco con peso {weight:.2f}"
            new_nodes = [f"{node_name}_part1", f"{node_name}_part2"]
        elif case_type == 'B':
            description = f"Caso B: Creare due nodi fittizi '{node_name}_part1' e '{node_name}_part2' con un arco uscente di peso {weight:.2f}"
            new_nodes = [f"{node_name}_part1", f"{node_name}_part2"]
        elif case_type == 'C':
            description = f"Caso C: Creare due nodi fittizi '{node_name}_part1' e '{node_name}_part2' con un arco entrante di peso {weight:.2f}"
            new_nodes = [f"{node_name}_part1", f"{node_name}_part2"]
        elif case_type == 'D':
            description = f"Caso D: Dividere il nodo in '{node_name}_part1' e '{node_name}_part2' collegati da un arco di peso {weight:.2f}"
            new_nodes = [f"{node_name}_part1", f"{node_name}_part2"]
        else:
            description = "Nessuna trasformazione necessaria"
            new_nodes = []
        
        transformations["nodes"][node_name] = {
            "case": case_type,
            "weight": float(weight),
            "in_edges_count": len(case_info['in_edges']),
            "out_edges_count": len(case_info['out_edges']),
            "description": description,
            "new_nodes": new_nodes
        }
    
    # Aggiungi statistiche sui casi
    case_counts = {'A': 0, 'B': 0, 'C': 0, 'D': 0, 'Other': 0}
    for case_info in node_cases.values():
        case_type = case_info['case']
        case_counts[case_type] += 1
    
    transformations["statistics"] = {
        "case_counts": case_counts,
        "total_nodes": len(node_cases),
        "nodes_to_transform": len(node_cases) - case_counts['Other'],
        "new_nodes_to_create": (len(node_cases) - case_counts['Other']) * 2
    }
    
    return transformations

def visualize_node_cases(graph_info, node_cases, output_file=None):
    """
    Crea una visualizzazione del grafo con i nodi colorati in base al loro caso.
    """
    G = nx.DiGraph()
    
    # Aggiungi nodi al grafo
    for node_name, case_info in node_cases.items():
        G.add_node(node_name, case=case_info['case'], weight=graph_info['node_weights'][node_name])
    
    # Aggiungi archi al grafo
    for node_name, case_info in node_cases.items():
        for edge in case_info['out_edges']:
            source, target, _ = edge
            G.add_edge(source, target)
    
    # Definisci colori per i casi
    case_colors = {
        'A': 'lightblue',
        'B': 'lightgreen',
        'C': 'salmon',
        'D': 'orange',
        'Other': 'gray'
    }
    
    # Assegna colori ai nodi in base al caso
    node_colors = [case_colors[G.nodes[node_name]['case']] for node_name in G.nodes]
    
    # Imposta dimensioni del grafo
    plt.figure(figsize=(12, 10))
    
    # Organizza layout
    pos = nx.spring_layout(G, seed=42)
    
    # Disegna il grafo
    nx.draw(G, pos, with_labels=True, node_color=node_colors, node_size=1500, font_size=10)
    
    # Aggiungi legenda
    for case, color in case_colors.items():
        plt.plot([], [], 'o', color=color, label=f'Caso {case}')
    plt.legend(loc='upper right')
    
    # Aggiungi titolo
    plt.title('Analisi dei Nodi del Grafo ONNX')
    
    # Salva o mostra l'immagine
    if output_file:
        plt.savefig(output_file)
        print(f"Grafo salvato in: {output_file}")
    else:
        plt.show()

def analyze_onnx_model(input_path, output_json_path=None, output_image_path=None):
    """
    Analizza un modello ONNX, identifica i casi per ciascun nodo e descrive le trasformazioni teoriche.
 
    """
    print(f"Caricamento del modello ONNX: {input_path}")
    model = onnx.load(input_path)
    
    # Analizza la struttura del grafo
    print("Analisi della struttura del grafo...")
    graph_info = analyze_graph_structure(model)
    
    # Identifica i casi per ciascun nodo
    print("Identificazione dei casi per ciascun nodo...")
    node_cases = identify_node_cases(graph_info)
    
    # Stampa i risultati dell'analisi
    print("\nRisultati dell'analisi:")
    case_counts = {'A': 0, 'B': 0, 'C': 0, 'D': 0, 'Other': 0}
    for node_name, case_info in node_cases.items():
        case_type = case_info['case']
        case_counts[case_type] += 1
        in_edges = len(case_info['in_edges'])
        out_edges = len(case_info['out_edges'])
        print(f"  Nodo {node_name}: Caso {case_type}, {in_edges} archi entranti, {out_edges} archi uscenti")
    
    print("\nRiepilogo dei casi:")
    for case_type, count in case_counts.items():
        print(f"  Caso {case_type}: {count} nodi")
    
    # Descrivi le trasformazioni teoriche
    print("\nDescrivendo le trasformazioni teoriche...")
    transformations = describe_transformations(graph_info, node_cases)
    
    # Visualizza il grafo
    if output_image_path:
        print(f"Creazione visualizzazione del grafo: {output_image_path}")
        visualize_node_cases(graph_info, node_cases, output_image_path)
    
    # Salva i risultati in JSON
    if output_json_path:
        print(f"Salvataggio dei risultati in: {output_json_path}")
        with open(output_json_path, 'w') as f:
            json.dump(transformations, f, indent=2)
    
    print("Analisi completata con successo!")
    return transformations

if __name__ == "__main__":
    # Esempio di utilizzo
    input_model = "simple_dnn.onnx"
    output_json = "node_analysis_results.json"
    output_image = "node_cases_visualization.png"
    analyze_onnx_model(input_model, output_json, output_image)