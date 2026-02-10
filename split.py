import onnx
import copy
from onnx import helper

def split_nodes_with_many_edges(model, max_edges=4):
    """
    Divide i nodi con più di max_edges archi entranti o uscenti in un modello ONNX.
    
    Args:
        model: Modello ONNX
        max_edges: Numero massimo di archi entranti o uscenti
        
    Returns:
        Modello ONNX modificato
    """
    # Crea una copia del modello
    modified_model = copy.deepcopy(model)
    
    # Mappiamo la struttura del grafo
    output_to_node = {}  # Mappa dei tensori di output ai nodi che li producono
    input_to_nodes = {}  # Mappa dei tensori di input ai nodi che li consumano
    node_indices = {}    # Indici dei nodi nel grafo
    
    # Mappiamo nodi, input e output
    for i, node in enumerate(modified_model.graph.node):
        node_name = node.name if node.name else f"{node.op_type}_{node.output[0]}"
        node_indices[node_name] = i
        
        # Mappiamo gli output
        for output in node.output:
            output_to_node[output] = node_name
        
        # Mappiamo gli input
        for input_tensor in node.input:
            if input_tensor not in input_to_nodes:
                input_to_nodes[input_tensor] = []
            input_to_nodes[input_tensor].append(node_name)
    
    # Identifichiamo i nodi da dividere
    nodes_to_split = []
    
    for node_name, node_idx in node_indices.items():
        node = modified_model.graph.node[node_idx]
        
        # Troviamo gli archi entranti e uscenti
        in_edges = []
        for input_tensor in node.input:
            if input_tensor in output_to_node:
                source_node = output_to_node[input_tensor]
                in_edges.append((source_node, node_name, input_tensor))
        
        out_edges = []
        for output_tensor in node.output:
            if output_tensor in input_to_nodes:
                for target_node in input_to_nodes[output_tensor]:
                    if target_node != node_name:  # Evita self-loops
                        out_edges.append((node_name, target_node, output_tensor))
        
        # Se il nodo ha troppi archi entranti o uscenti, lo aggiungiamo alla lista da dividere
        if len(in_edges) > max_edges or len(out_edges) > max_edges:
            nodes_to_split.append((node_name, node_idx, in_edges, out_edges, node))
    
    print(f"Nodi da dividere: {len(nodes_to_split)}")
    
    # Per ogni nodo da dividere, creiamo due nuovi nodi
    new_nodes = []
    nodes_to_remove = []
    
    for node_name, node_idx, in_edges, out_edges, original_node in nodes_to_split:
        print(f"Dividendo il nodo {node_name} con {len(in_edges)} archi entranti e {len(out_edges)} archi uscenti")
        
        # Crea un tensore intermedio che collegherà i due nuovi nodi
        intermediate_tensor = f"{node_name}_intermediate"
        
        # Crea il primo nodo per gestire gli input
        input_node_name = f"{node_name}_in"
        input_node = helper.make_node(
            "Identity",
            inputs=[e[2] for e in in_edges] if len(in_edges) == 1 else [e[2] for e in in_edges[:1]],
            outputs=[intermediate_tensor],
            name=input_node_name
        )
        
        # Crea il secondo nodo, mantenendo il tipo originale
        output_node_name = f"{node_name}_out"
        output_node = helper.make_node(
            original_node.op_type,
            inputs=[intermediate_tensor] + list(original_node.input[1:]),
            outputs=list(original_node.output),
            name=output_node_name
        )
        
        # Copiamo gli attributi dal nodo originale
        for attr in original_node.attribute:
            output_node.attribute.append(attr)
        
        # Aggiungiamo i nuovi nodi alla lista
        new_nodes.append(input_node)
        new_nodes.append(output_node)
        
        # Aggiungiamo il nodo originale alla lista da rimuovere
        nodes_to_remove.append(node_idx)
    
    # Rimuoviamo i nodi originali e aggiungiamo i nuovi nodi
    # Nota: dobbiamo farlo in ordine inverso per evitare problemi con gli indici
    for idx in sorted(nodes_to_remove, reverse=True):
        del modified_model.graph.node[idx]
    
    for node in new_nodes:
        modified_model.graph.node.append(node)
    
    # Verifichiamo che il modello sia valido
    try:
        onnx.checker.check_model(modified_model)
        print("Modello modificato è valido")
    except Exception as e:
        print(f"Avvertenza: il modello modificato potrebbe non essere valido: {e}")
    
    return modified_model

def main():
    # Carica un modello ONNX
    model_path = "simple_dnn.onnx"
    try:
        model = onnx.load(model_path)
        print(f"Modello ONNX caricato: {model_path}")
        
        # Analizza la connettività prima dello splitting
        print("\nAnalisi del modello originale:")
        for i, node in enumerate(model.graph.node):
            print(f"Nodo {i}: {node.name} ({node.op_type})")
            print(f"  Input: {len(node.input)}")
            print(f"  Output: {len(node.output)}")
        
        # Applica lo splitting dei nodi
        modified_model = split_nodes_with_many_edges(model, max_edges=3)
        
        # Analizza la connettività dopo lo splitting
        print("\nAnalisi del modello modificato:")
        for i, node in enumerate(modified_model.graph.node):
            print(f"Nodo {i}: {node.name} ({node.op_type})")
            print(f"  Input: {len(node.input)}")
            print(f"  Output: {len(node.output)}")
        
        # Salva il modello modificato
        output_path = "split_nodes_model.onnx"
        onnx.save(modified_model, output_path)
        print(f"\nModello modificato salvato in: {output_path}")
        
    except Exception as e:
        print(f"Errore: {e}")

if __name__ == "__main__":
    main()