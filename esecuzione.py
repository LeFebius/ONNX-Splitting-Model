import onnx
import numpy as np
import copy
import json
from onnx import numpy_helper, helper

# Funzioni importate da onnx_node_analysis.py
def analyze_graph_structure(model):
    """
    Analizza la struttura del grafo ONNX identificando nodi, connessioni e pesi.

    """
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
        # Conta gli archi entranti (solo da altri nodi, non initializers)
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
                    if target_node != node_name:  # Evita self-loops
                        out_edges.append((node_name, target_node, output_tensor))
        
        # Determina il caso in base ai conteggi
        if len(in_edges) == 0 and len(out_edges) >= 1:
            case = 'A'  # Caso A: Nodo iniziale
        elif (len(in_edges) == 1 and len(out_edges) == 1) or (len(in_edges) >= 2 and len(out_edges) == 1):
            case = 'B'  # Caso B: Peso va all'arco uscente
        elif len(in_edges) == 1 and len(out_edges) >= 2:
            case = 'C'  # Caso C: Peso va all'arco entrante
        elif len(in_edges) >= 2 and len(out_edges) >= 2:
            case = 'D'  # Caso D: Nodo diviso, peso all'arco di collegamento
        else:
            case = 'Other'  # Altri casi
        
        node_cases[node_name] = {
            'case': case,
            'in_edges': in_edges,
            'out_edges': out_edges
        }
    
    return node_cases

# Funzione di trasformazione
def transfer_weights_to_edges(model, graph_info, node_cases):
    """
    Trasferisce i pesi dai nodi agli archi sostituendo i nodi con nodi fittizi.
 
    """
    # Crea una copia del modello per non modificare l'originale
    modified_model = copy.deepcopy(model)
    node_weights = graph_info['node_weights']
    
    # Prepara le liste per le modifiche
    nodes_to_add = []
    node_indices = {}
    
    # Mappa i nodi ai loro indici nel grafo
    for i, node in enumerate(modified_model.graph.node):
        node_name = node.name if node.name else f"{node.op_type}_{i}"
        node_indices[node_name] = i
    
    # Lista di nodi da rimuovere (indici)
    nodes_to_remove = []
    
    # Elabora ciascun nodo in base al suo caso
    for node_name, case_info in node_cases.items():
        case_type = case_info['case']
        if case_type == 'Other':
            continue  # Ignora i nodi che non richiedono trasformazioni
            
        weight = node_weights[node_name]
        
        print(f"\nElaborazione nodo {node_name} (Caso {case_type}, Peso: {weight:.2f})")
        
        # Ottieni il nodo originale
        node_idx = node_indices.get(node_name)
        if node_idx is None:
            print(f"  Avviso: Nodo {node_name} non trovato nel grafo")
            continue
        
        original_node = modified_model.graph.node[node_idx]
        
        # Gestisci i diversi casi
        if case_type == 'A' or case_type == 'B':
            # Casi A/B: Peso va all'arco in uscita
            dummy_output = f"{node_name}_dummy_output"
            
            # Primo nodo: input originali -> output dummy
            dummy_node1 = helper.make_node(
                op_type=original_node.op_type,
                inputs=list(original_node.input),
                outputs=[dummy_output],
                name=f"{node_name}_part1",
                domain=original_node.domain
            )
            
            # Copia gli attributi
            for attr in original_node.attribute:
                dummy_node1.attribute.append(attr)
            
            # Secondo nodo: output dummy -> output originali
            dummy_node2 = helper.make_node(
                op_type="Identity",
                inputs=[dummy_output],
                outputs=list(original_node.output),
                name=f"{node_name}_part2"
            )
            
            nodes_to_add.extend([dummy_node1, dummy_node2])
            nodes_to_remove.append(node_idx)
            
            print(f"  Creati nodi: {dummy_node1.name}, {dummy_node2.name}")
            print(f"  Peso trasferito all'arco tra i nodi")
        
        elif case_type == 'C':
            # Caso C: Peso va all'arco entrante
            dummy_input = f"{node_name}_dummy_input"
            
            # Primo nodo: input originali -> input dummy
            dummy_node1 = helper.make_node(
                op_type="Identity",
                inputs=list(original_node.input),
                outputs=[dummy_input],
                name=f"{node_name}_part1"
            )
            
            # Secondo nodo: input dummy -> output originali
            dummy_node2 = helper.make_node(
                op_type=original_node.op_type,
                inputs=[dummy_input],
                outputs=list(original_node.output),
                name=f"{node_name}_part2",
                domain=original_node.domain
            )
            
            # Copia gli attributi
            for attr in original_node.attribute:
                dummy_node2.attribute.append(attr)
            
            nodes_to_add.extend([dummy_node1, dummy_node2])
            nodes_to_remove.append(node_idx)
            
            print(f"  Creati nodi: {dummy_node1.name}, {dummy_node2.name}")
            print(f"  Peso trasferito all'arco tra i nodi")
        
        elif case_type == 'D':
            # Caso D: Nodo diviso in due
            intermediate_tensor = f"{node_name}_intermediate"
            
            # Dividi gli input originali in due gruppi
            original_inputs = list(original_node.input)
            mid_point = len(original_inputs) // 2
            inputs_part1 = original_inputs[:mid_point]
            inputs_part2 = original_inputs[mid_point:]
            
            # Assicurati che entrambe le parti abbiano almeno un input
            if not inputs_part1:
                inputs_part1 = [original_inputs[0]]
                inputs_part2 = original_inputs[1:] if len(original_inputs) > 1 else []
            elif not inputs_part2:
                inputs_part2 = [original_inputs[-1]]
                inputs_part1 = original_inputs[:-1] if len(original_inputs) > 1 else []
            
            # Primo nodo: metà input -> output intermedio
            dummy_node1 = helper.make_node(
                op_type=original_node.op_type,
                inputs=inputs_part1,
                outputs=[intermediate_tensor],
                name=f"{node_name}_part1",
                domain=original_node.domain
            )
            
            # Copia gli attributi
            for attr in original_node.attribute:
                dummy_node1.attribute.append(attr)
            
            # Secondo nodo: metà input + output intermedio -> output originali
            dummy_node2 = helper.make_node(
                op_type=original_node.op_type,
                inputs=inputs_part2 + [intermediate_tensor],
                outputs=list(original_node.output),
                name=f"{node_name}_part2",
                domain=original_node.domain
            )
            
            # Copia gli attributi
            for attr in original_node.attribute:
                dummy_node2.attribute.append(attr)
            
            nodes_to_add.extend([dummy_node1, dummy_node2])
            nodes_to_remove.append(node_idx)
            
            print(f"  Creati nodi: {dummy_node1.name}, {dummy_node2.name}")
            print(f"  Peso trasferito all'arco di collegamento: {intermediate_tensor}")
    
    # Rimuovi i nodi originali (in ordine inverso per non invalidare gli indici)
    nodes_to_remove.sort(reverse=True)
    for idx in nodes_to_remove:
        del modified_model.graph.node[idx]
    
    # Aggiungi i nuovi nodi
    modified_model.graph.node.extend(nodes_to_add)
    
    print(f"\nModifiche al grafo completate:")
    print(f"  Nodi rimossi: {len(nodes_to_remove)}")
    print(f"  Nuovi nodi aggiunti: {len(nodes_to_add)}")
    
    return modified_model, len(nodes_to_remove), len(nodes_to_add)

def transform_onnx_model(input_path, output_path, output_json_path=None):
    """
    Trasforma un modello ONNX trasferendo i pesi dai nodi agli archi.

    """
    print(f"Caricamento del modello ONNX: {input_path}")
    model = onnx.load(input_path)
    
    # Esegui l'analisi completa
    print("Analisi del modello...")
    graph_info = analyze_graph_structure(model)
    node_cases = identify_node_cases(graph_info)
    
    # Statistiche dei casi
    case_counts = {'A': 0, 'B': 0, 'C': 0, 'D': 0, 'Other': 0}
    for case_info in node_cases.values():
        case_type = case_info['case']
        case_counts[case_type] += 1
    
    # Applica le trasformazioni
    print("\nTrasferimento dei pesi dai nodi agli archi...")
    modified_model, nodes_removed, nodes_added = transfer_weights_to_edges(model, graph_info, node_cases)
    
    # Salva il modello modificato
    print(f"\nSalvataggio del modello trasformato: {output_path}")
    onnx.save(modified_model, output_path)
    
    # Prepara i risultati per il JSON
    results = {
        "input_model": input_path,
        "output_model": output_path,
        "nodes_analyzed": len(node_cases),
        "case_statistics": case_counts,
        "transformations": {
            "total_nodes_transformed": nodes_removed,
            "total_new_nodes_created": nodes_added
        },
        "node_transformations": {
            node_name: {
                "case": case_info['case'],
                "in_edges": len(case_info['in_edges']),
                "out_edges": len(case_info['out_edges']),
                "new_nodes": [f"{node_name}_part1", f"{node_name}_part2"] if case_info['case'] != 'Other' else []
            }
            for node_name, case_info in node_cases.items()
        }
    }
    
    # Salva i risultati in JSON se specificato
    if output_json_path:
        print(f"Salvataggio dei risultati in: {output_json_path}")
        with open(output_json_path, 'w') as f:
            json.dump(results, f, indent=2)
    
    print("Trasformazione completata con successo!")
    return modified_model

if __name__ == "__main__":
    # Esempio di utilizzo
    input_model = "simple_dnn.onnx"
    output_model = "weight_transferred_model.onnx"
    output_json = "transformation_results.json"
    
    # Esegui la trasformazione e salva i risultati in JSON
    transform_onnx_model(input_model, output_model, output_json)