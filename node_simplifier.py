import re
import pandas as pd

def simplify_node_name(node_name, graph=None, nx_to_onnx=None):
    """
    Semplifica i nomi dei nodi usando lo STESSO pattern di GraphVisualizer.
    """
    node_str = str(node_name)
    
    # Gestisci nodi dummy
    if any(suffix in node_str for suffix in ['_pre', '_post', '_in', '_out']):
        base_name = node_str.split('_')[0]
        suffix = node_str.split('_')[-1]
        base_smart = simplify_node_name(base_name, graph, nx_to_onnx)
        return f"{base_smart}_{suffix}"
    
    # Abbreviazioni
    op_abbreviations = {
        'Conv': 'Conv',
        'Relu': 'ReLU', 
        'Add': 'Add',
        'Mul': 'Mul',
        'MatMul': 'MM',
        'Gemm': 'Gemm',
        'BatchNormalization': 'BN',
        'MaxPool': 'Pool',
        'Concat': 'Cat',
        'Reshape': 'Rsh',
        'Transpose': 'Tsp',
        'Flatten': 'Flat',
        'Dropout': 'Drop'
    }
    
    # Se abbiamo informazioni ONNX, usale (come GraphVisualizer)
    if nx_to_onnx and node_name in nx_to_onnx:
        onnx_node = nx_to_onnx[node_name]
        op_type = onnx_node.op_type
        
        op_short = op_abbreviations.get(op_type, op_type[:4])
        
        # Aggiungi numero se ci sono più nodi dello stesso tipo
        if graph:
            node_count = sum(1 for n in graph.nodes() 
                           if n in nx_to_onnx and nx_to_onnx[n].op_type == op_type)
            
            if node_count > 1:
                same_type_nodes = [n for n in graph.nodes() 
                                 if n in nx_to_onnx and nx_to_onnx[n].op_type == op_type]
                try:
                    idx = same_type_nodes.index(node_name) + 1
                    return f"{op_short}{idx}"
                except ValueError:
                    return f"{op_short}?"
            else:
                return op_short
        else:
            return op_short
    
    # Fallback per nodi senza informazioni ONNX
    if '/' in node_str:
        parts = node_str.split('/')
        last_part = parts[-1]
        
        # Cerca patterns comuni
        if 'conv' in last_part.lower():
            return 'Conv'
        elif 'relu' in last_part.lower():
            return 'ReLU'
        elif 'add' in last_part.lower():
            return 'Add'
        elif 'mul' in last_part.lower():
            return 'Mul'
        elif 'pool' in last_part.lower():
            return 'Pool'
        elif 'bn' in last_part.lower() or 'batch' in last_part.lower():
            return 'BN'
        elif 'gemm' in last_part.lower():
            return 'Gemm'
        else:
            # Usa le prime lettere significative
            clean_part = ''.join(c for c in last_part if c.isalnum())
            return clean_part[:4] if len(clean_part) > 4 else clean_part
    else:
        # Nome semplice senza /
        clean_name = ''.join(c for c in node_str if c.isalnum())
        return clean_name[:5] if len(clean_name) > 5 else clean_name

def create_node_mapping(edges_df, graph=None, nx_to_onnx=None):
    
    print("Creando mapping nomi semplificati ")
    
    # Estrai tutti i nodi unici
    original_nodes = set(edges_df['source'].tolist() + edges_df['target'].tolist())
    
    node_mapping = {}
    simplified_counts = {}
    
    for node in original_nodes:
        simple_name = simplify_node_name(node, graph, nx_to_onnx)
        
        # Se il nome semplificato è già usato, aggiungi numero
        if simple_name in simplified_counts:
            simplified_counts[simple_name] += 1
            simple_name = f"{simple_name}{simplified_counts[simple_name]}"
        else:
            simplified_counts[simple_name] = 1
        
        node_mapping[node] = simple_name
    
    print(f" Mapping creato per {len(node_mapping)} nodi (compatibile GraphVisualizer)")
    
    # Mostra alcuni esempi
    examples = list(node_mapping.items())[:3]
    for orig, simple in examples:
        print(f"   {orig} → {simple}")
    if len(node_mapping) > 3:
        print(f"   ... e altri {len(node_mapping)-3} nodi")
    
    return node_mapping

def apply_mapping_to_edges(edges_df, node_mapping):
    
    edges_simple = edges_df.copy()
    edges_simple['source'] = edges_simple['source'].map(node_mapping)
    edges_simple['target'] = edges_simple['target'].map(node_mapping)
    
    return edges_simple

def save_mapping(node_mapping, filename="node_mapping.csv"):
    
    mapping_df = pd.DataFrame(
        list(node_mapping.items()), 
        columns=['nome_originale', 'nome_semplificato']
    )
    mapping_df.to_csv(filename, index=False)
    print(f"Mapping salvato in {filename}")

def simplify_edges_dataframe(edges_df, graph=None, nx_to_onnx=None, save_mapping_file=True):
     
    # Crea mapping
    node_mapping = create_node_mapping(edges_df, graph, nx_to_onnx)
    
    # Applica mapping
    edges_simple = apply_mapping_to_edges(edges_df, node_mapping)
    
    # Salva mapping se richiesto
    if save_mapping_file:
        save_mapping(node_mapping)
    
    print("Semplificazione completata")
    return edges_simple, node_mapping

# Funzioni di utilità per casi specifici
def get_cluster_simplified_names(partition, G_ig, node_mapping_reverse=None):
    """
    Ottieni nomi semplificati per i nodi di ogni cluster.
    """
    cluster_names = []
    for cluster in partition:
        cluster_nodes = [G_ig.vs[node_idx]["name"] for node_idx in cluster]
        cluster_names.append(cluster_nodes)
    
    return cluster_names

if __name__ == "__main__":
    # Test del modulo
    print("🧪 Test node_simplifier")
    
    # Test nomi di esempio (inclusi pattern ONNX)
    test_names = [
        "/model/features/0/conv2d",
        "/model/classifier/1/relu", 
        "/model/dense_layer/gemm",
        "batch_norm_1",
        "some_node_pre",
        "complex/path/to/maxpool2d",
        "/Add",  # Pattern ONNX diretto
        "/Mul_2"  # Pattern ONNX con numero
    ]
    
    print("\n Test semplificazione nomi:")
    for name in test_names:
        simple = simplify_node_name(name)
        print(f"   {name} → {simple}")
        
    print("\n🔗 Test con informazioni ONNX simulate:")
    # Simula nodi ONNX
    class MockONNXNode:
        def __init__(self, op_type):
            self.op_type = op_type
    
    mock_nx_to_onnx = {
        "node1": MockONNXNode("Conv"),
        "node2": MockONNXNode("Conv"), 
        "node3": MockONNXNode("Relu")
    }
    
    mock_graph_nodes = ["node1", "node2", "node3"]
    class MockGraph:
        def nodes(self):
            return mock_graph_nodes
    
    mock_graph = MockGraph()
    
    for node in ["node1", "node2", "node3"]:
        simple = simplify_node_name(node, mock_graph, mock_nx_to_onnx)
        print(f"   {node} → {simple}")
        
    print("\n Test completato")