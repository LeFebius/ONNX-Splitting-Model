import onnx
import numpy as np
import math
from onnx import numpy_helper, helper, AttributeProto, TensorProto
import copy

def transfer_and_remove_weights_in_onnx(onnx_model):
    """
    Trasferisce i pesi dai nodi agli archi in un modello ONNX e modifica il modello
    per ridurre i pesi originali dei nodi.
    
    Args:
        onnx_model: Modello ONNX caricato
        
    Returns:
        Modello ONNX modificato con pesi trasferiti agli archi
    """
    # Creare una copia del modello per non modificare l'originale
    model = copy.deepcopy(onnx_model)
    
    # Estrarre gli inizializzatori (pesi del modello)
    initializers = {}
    for initializer in model.graph.initializer:
        # Convertire il tensore di inizializzazione in un array numpy
        np_array = numpy_helper.to_array(initializer)
        # Calcolare la somma dei valori assoluti come misura del "peso"
        weight_value = np.sum(np.abs(np_array))
        initializers[initializer.name] = {
            'shape': np_array.shape,
            'weight': float(weight_value),
            'data': np_array
        }
    
    print(f"Inizializzatori trovati: {len(initializers)}")
    for name, info in initializers.items():
        print(f"  - {name}: forma {info['shape']}, peso totale {info['weight']:.4f}")
    
    # Dizionari per tracciare la struttura del grafo
    node_weights = {}          # Peso associato a ciascun nodo
    output_to_node = {}        # Mappa dei tensori di output ai loro nodi produttori
    input_to_nodes = {}        # Mappa dei tensori di input ai nodi che li consumano
    node_inputs = {}           # Lista di input per ciascun nodo
    node_outputs = {}          # Lista di output per ciascun nodo
    edge_weights = {}          # Pesi da trasferire a ciascun "arco" (connessione)
    node_indices = {}          # Indici dei nodi nel grafo
    
    # Mappare nodi, input e output
    for i, node in enumerate(model.graph.node):
        node_name = node.name if node.name else f"{node.op_type}_{node.output[0]}"
        node_indices[node_name] = i
        
        # Inizializzare il peso del nodo
        node_weight = 0.0
        
        # Sommare i pesi degli inizializzatori usati da questo nodo
        for input_tensor in node.input:
            if input_tensor in initializers:
                node_weight += initializers[input_tensor]['weight']
        
        # Se non ci sono pesi di inizializzazione, assegnare un peso basato sul tipo di operazione
        if node_weight == 0:
            if node.op_type in ['Conv', 'Gemm', 'MatMul']:
                node_weight = 100.0
            else:
                node_weight = 10.0
        
        node_weights[node_name] = node_weight
        
        # Mappare gli output a questo nodo
        node_outputs[node_name] = list(node.output)
        for output in node.output:
            output_to_node[output] = node_name
        
        # Mappare gli input
        node_inputs[node_name] = list(node.input)
        for input_tensor in node.input:
            if input_tensor not in input_to_nodes:
                input_to_nodes[input_tensor] = []
            input_to_nodes[input_tensor].append(node_name)
    
    print(f"\nNodi trovati: {len(node_weights)}")
    for node_name, weight in node_weights.items():
        print(f"  - {node_name}: peso {weight:.4f}")
    
    # Trasferire i pesi dai nodi agli archi
    for node_name, weight in node_weights.items():
        # Contare gli archi in entrata e in uscita
        in_edges = []
        for input_tensor in node_inputs[node_name]:
            # Considerare solo connessioni tra nodi (non inizializzatori)
            if input_tensor in output_to_node:
                source_node = output_to_node[input_tensor]
                in_edges.append((source_node, node_name, input_tensor))
        
        out_edges = []
        for output_tensor in node_outputs[node_name]:
            if output_tensor in input_to_nodes:
                for target_node in input_to_nodes[output_tensor]:
                    out_edges.append((node_name, target_node, output_tensor))
        
        # Distribuire il peso proporzionalmente
        total_edges = len(in_edges) + len(out_edges)
        if total_edges == 0:
            continue  # Nodo isolato
            
        in_weight = weight * (len(in_edges) / total_edges) if total_edges > 0 else 0
        out_weight = weight * (len(out_edges) / total_edges) if total_edges > 0 else 0
        
        print(f"\nNodo: {node_name}, peso: {weight:.4f}")
        print(f"  Archi entranti: {len(in_edges)}, peso da distribuire: {in_weight:.4f}")
        print(f"  Archi uscenti: {len(out_edges)}, peso da distribuire: {out_weight:.4f}")
        
        # Distribuire peso agli archi entranti
        if len(in_edges) == 1:
            edge = in_edges[0]
            edge_key = (edge[0], edge[1], edge[2])
            if edge_key not in edge_weights:
                edge_weights[edge_key] = 0
            edge_weights[edge_key] += in_weight
            print(f"  Arco unico entrante {edge[0]} → {edge[1]}: +{in_weight:.4f}")
        elif len(in_edges) > 1:
            # Strategia basata sull'entropia per archi multipli
            source_nodes = [edge[0] for edge in in_edges]
            degrees = []
            for source in source_nodes:
                # Contare il numero di connessioni per ciascun nodo sorgente
                degree = len(node_outputs.get(source, []))
                degrees.append(degree)
            
            # Calcolare l'inverso dell'entropia
            inverse_entropy = [1 / (1 + math.log(degree)) if degree > 1 else 1.0 for degree in degrees]
            
            # Normalizzare
            total_inverse_entropy = sum(inverse_entropy)
            if total_inverse_entropy > 0:
                coefficients = [ie / total_inverse_entropy for ie in inverse_entropy]
            else:
                coefficients = [1.0 / len(in_edges)] * len(in_edges)
            
            # Assegnare pesi agli archi
            for i, edge in enumerate(in_edges):
                edge_key = (edge[0], edge[1], edge[2])
                if edge_key not in edge_weights:
                    edge_weights[edge_key] = 0
                edge_weight = in_weight * coefficients[i]
                edge_weights[edge_key] += edge_weight
                print(f"  Arco entrante {edge[0]} → {edge[1]}: +{edge_weight:.4f} (coef: {coefficients[i]:.4f})")
        
        # Distribuire peso agli archi uscenti
        if len(out_edges) == 1:
            edge = out_edges[0]
            edge_key = (edge[0], edge[1], edge[2])
            if edge_key not in edge_weights:
                edge_weights[edge_key] = 0
            edge_weights[edge_key] += out_weight
            print(f"  Arco unico uscente {edge[0]} → {edge[1]}: +{out_weight:.4f}")
        elif len(out_edges) > 1:
            target_nodes = [edge[1] for edge in out_edges]
            degrees = []
            for target in target_nodes:
                degree = len(node_inputs.get(target, []))
                degrees.append(degree)
            
            inverse_entropy = [1 / (1 + math.log(degree)) if degree > 1 else 1.0 for degree in degrees]
            
            total_inverse_entropy = sum(inverse_entropy)
            if total_inverse_entropy > 0:
                coefficients = [ie / total_inverse_entropy for ie in inverse_entropy]
            else:
                coefficients = [1.0 / len(out_edges)] * len(out_edges)
            
            for i, edge in enumerate(out_edges):
                edge_key = (edge[0], edge[1], edge[2])
                if edge_key not in edge_weights:
                    edge_weights[edge_key] = 0
                edge_weight = out_weight * coefficients[i]
                edge_weights[edge_key] += edge_weight
                print(f"  Arco uscente {edge[0]} → {edge[1]}: +{edge_weight:.4f} (coef: {coefficients[i]:.4f})")
    
    # Verificare la conservazione della somma dei pesi
    total_node_weight = sum(node_weights.values())
    total_edge_weight = sum(edge_weights.values())
    
    print(f"\nRisultati finali:")
    print(f"Somma dei pesi dei nodi: {total_node_weight:.4f}")
    print(f"Somma dei pesi degli archi: {total_edge_weight:.4f}")
    print(f"Differenza: {total_node_weight - total_edge_weight:.4f}")
    
    # MODIFICA DEL MODELLO: PARTE 1 - RIDURRE I PESI DEI NODI
    print("\n--- Modifica del modello ONNX ---")
    
    # Fattore per ridurre i pesi degli inizializzatori
    reduction_factor = 0.1  # Riduciamo al 10% del valore originale
    
    # Modificare i tensori di inizializzazione per ridurre i loro pesi
    new_initializers = []
    for initializer in model.graph.initializer:
        # Ottenere il tensore originale
        np_array = numpy_helper.to_array(initializer)
        
        # Ridurre i valori del tensore applicando il fattore di riduzione
        reduced_array = np_array * reduction_factor
        
        # Creare un nuovo tensore con i valori ridotti
        new_tensor = numpy_helper.from_array(reduced_array, initializer.name)
        new_initializers.append(new_tensor)
        
        original_weight = np.sum(np.abs(np_array))
        new_weight = np.sum(np.abs(reduced_array))
        print(f"Inizializzatore {initializer.name}: peso {original_weight:.4f} → {new_weight:.4f}")
    
    # Sostituire gli inizializzatori originali con quelli nuovi
    del model.graph.initializer[:]
    model.graph.initializer.extend(new_initializers)
    
    
    # # MODIFICA DEL MODELLO: PARTE 2 - AGGIUNGERE ATTRIBUTI DI PESO AGLI ARCHI
    # print("\n--- Aggiunta di informazioni sui pesi agli archi ---")
    
    # # Per ogni arco con peso, aggiungere un attributo al nodo di destinazione con il valore del peso
    # edge_attributes_added = 0
    
    # for edge_key, weight in edge_weights.items():
    #     source_node, target_node, tensor_name = edge_key
    #     target_idx = node_indices.get(target_node)
        
    #     if target_idx is not None:
    #         # Creare il nome dell'attributo basato sulla sorgente e sul tensore
    #         attr_name = f"edge_weight_{source_node.replace('/', '_')}_{tensor_name.replace('/', '_')}"
            
    #         # Aggiungere attributo di peso al nodo di destinazione
    #         attr = helper.make_attribute(attr_name, float(weight))
    #         model.graph.node[target_idx].attribute.append(attr)
            
    #         edge_attributes_added += 1
    #         print(f"Aggiunto attributo {attr_name}={weight:.4f} al nodo {target_node}")
    
    # print(f"\nTotale attributi di arco aggiunti: {edge_attributes_added}")
    
    # MODIFICA DEL MODELLO: PARTE 3 - CREARE MAPPA DEI PESI DEGLI ARCHI
    # Questo crea un tensore aggiuntivo che memorizza i pesi di tutti gli archi per riferimento
    
    # Creare un tensore che contenga i pesi degli archi per riferimento
    # edge_map = np.zeros((len(edge_weights), 3), dtype=np.float32)
    # edge_names = []
    
    # for i, (edge_key, weight) in enumerate(edge_weights.items()):
    #     source_node, target_node, _ = edge_key
    #     # Convertire i nomi dei nodi in indici
    #     source_idx = list(node_indices.keys()).index(source_node) if source_node in node_indices else -1
    #     target_idx = list(node_indices.keys()).index(target_node) if target_node in node_indices else -1
        
    #     edge_map[i] = [source_idx, target_idx, weight]
    #     edge_names.append(f"{source_node}→{target_node}")
    
    # # Aggiungere questo tensore al modello come inizializzatore
    # edge_map_tensor = helper.make_tensor(
    #     name="edge_weights_map",
    #     data_type=TensorProto.FLOAT,
    #     dims=edge_map.shape,
    #     vals=edge_map.flatten().tolist()
    # )
    
    # model.graph.initializer.append(edge_map_tensor)
    
    # # Aggiungere anche i nomi degli archi come tensore stringa
    # print("\nMappa dei pesi degli archi creata e aggiunta al modello")
    

    return model

def main():
    model_path = "simple_dnn.onnx"
    onnx_model = onnx.load(model_path)
    print(f"Modello ONNX caricato: {model_path}")

    # Trasferire i pesi e modificare il modello
    modified_model = transfer_and_remove_weights_in_onnx(onnx_model)
    
    # Salvare il modello modificato
    output_path = "modified_model.onnx"
    onnx.save(modified_model, output_path)
    print(f"\nModello modificato salvato in: {output_path}")
    
    return modified_model

if __name__ == "__main__":
    main()