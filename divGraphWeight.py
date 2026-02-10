import onnx
import networkx as nx
import matplotlib.pyplot as plt
import csv
import networkx as nx
import numpy as np
from onnx import numpy_helper
import json

# Classe per rappresentare un nodo del grafo
class GraphNode:
    def __init__(self, node_id, op_type):
        self.id = node_id
        self.op_type = op_type
        self.mac_value = 0
        self.inputs = []
        self.outputs = []
    
    def add_input(self, input_id):
        self.inputs.append(input_id)
    
    def add_output(self, output_id):
        self.outputs.append(output_id)
    
    def set_mac_value(self, mac):
        self.mac_value = mac

def onnx_node_attributes_to_dict(args):
    """
    Parse ONNX attributes to Python dictionary
    :param args: ONNX attributes object
    :return: Python dictionary
    """
    def onnx_attribute_to_dict(onnx_attr):
        """
        Parse ONNX attribute
        :param onnx_attr: ONNX attribute
        :return: Python data type
        """
        if onnx_attr.HasField('t'):
            return numpy_helper.to_array(getattr(onnx_attr, 't'))

        for attr_type in ['f', 'i', 's']:
            if onnx_attr.HasField(attr_type):
                return getattr(onnx_attr, attr_type)

        for attr_type in ['floats', 'ints', 'strings']:
            if getattr(onnx_attr, attr_type):
                return list(getattr(onnx_attr, attr_type))
    return {arg.name: onnx_attribute_to_dict(arg) for arg in args}

def calculate_macs(model: onnx.ModelProto) -> int:

    onnx_nodes = model.graph.node
    onnx_weights = model.graph.initializer

    graph_weights = [w.name for w in onnx_weights]
    graph_outputs = {i.name: i.name for i in model.graph.output}

    print(graph_weights)

    input_sample = {}
    type_mapping = {
        1: np.float32,
        7: np.int64,
        11: np.float64
    }

    def to_dims(v: onnx.ValueInfoProto) -> [int]:
        return [i.dim_value for i in v.type.tensor_type.shape.dim]

    for graph_input in model.graph.input:
        print(graph_input.name)
        if graph_input.name not in graph_weights:
            input_sample[graph_input.name] = \
                np.zeros(to_dims(graph_input),
                         dtype=type_mapping[graph_input.type.tensor_type.elem_type])

    output_mapping = {k: i for i, k in enumerate(graph_outputs)}

    for n in onnx_nodes:
        for o in n.output:
            if o in graph_outputs:
                continue
            intermediate_layer_value_info = onnx.helper.ValueInfoProto()
            intermediate_layer_value_info.name = o
            model.graph.output.extend([intermediate_layer_value_info])
            output_mapping[o] = len(graph_outputs)
            graph_outputs[o] = o
            assert len(model.graph.output) == len(graph_outputs)
            assert len(model.graph.output) == len(output_mapping)

    try:
        shaped_model = model
        del shaped_model.graph.value_info[:]
        shaped_model = onnx.shape_inference.infer_shapes(shaped_model, data_prop=True, strict_mode=True)

        output_shapes = {**{i.name: to_dims(i) for i in shaped_model.graph.value_info},
                         **{i.name: to_dims(i) for i in shaped_model.graph.input},
                         **{i.name: to_dims(i) for i in shaped_model.graph.output},
                         }
    except Exception as e:
        print("Shape inference failure:", e)
        output_shapes = {}

    for w in model.graph.initializer:
        output_shapes[w.name] = list(w.dims)

    def conv_macs(node, input_shape, output_shape, attrs):
        kernel_ops = np.prod(attrs['kernel_shape'])  # Kw x Kh
        bias_ops = len(node.input) == 3

        group = 1
        if 'group' in attrs:
            group = attrs['group']

        in_channels = input_shape[1]

        return np.prod(output_shape) * (in_channels // group * kernel_ops)  # + bias_ops

    def gemm_macs(node, input_shape, output_shape, attrs):
        # Gestione input_shape
        if input_shape is None or 0 in input_shape:
            print(f"Attenzione: input_shape contiene 0 o è None: {input_shape}")
            if input_shape is None:
                input_shape = [1, 4]  # Valore predefinito ragionevole
            else:
                input_shape = [1 if dim == 0 else dim for dim in input_shape]
            print(f"Nuovo input_shape: {input_shape}")
        
        # Gestione output_shape
        if output_shape is None or 0 in output_shape:
            print(f"Attenzione: output_shape contiene 0 o è None: {output_shape}")
            if output_shape is None:
                output_shape = [1, 8]  # Valore predefinito ragionevole
            else:
                output_shape = [1 if dim == 0 else dim for dim in output_shape]
            print(f"Nuovo output_shape: {output_shape}")
        
        # Calcolo delle MAC
        try:
            result = np.prod(input_shape) * output_shape[-1]
            print(f"GEMM MACs per nodo: {result}")
            return result
        except Exception as e:
            print(f"Errore nel calcolo delle MAC: {e}")
            return 0  # Ritorniamo 0 invece di None in caso di errore
        
    def bn_macs(node, input_shape, output_shape, attrs):
        batch_macs = np.prod(output_shape)
        if len(node.input) == 5:
            batch_macs *= 2
        return batch_macs

    def upsample_macs(node, input_shape, output_shape, attrs):
        if 'mode' in attrs:
            if attrs['mode'].decode('utf-8') == 'nearest':
                return 0
            if attrs['mode'].decode('utf-8') == 'linear':
                return np.prod(output_shape) * 11
        else:
            return 0

    def relu_macs(node, input_shape, output_shape, attrs):
        return np.prod(input_shape)

    def no_macs(*args, **kwargs):
        return 0

    mac_calculators = {
        'Conv': conv_macs,
        'ConvTranspose': conv_macs,
        'Constant': no_macs,
        'Gemm': gemm_macs,
        'MatMul': gemm_macs,
        'BatchNormalization': bn_macs,
        'Relu': relu_macs,
        'Add': relu_macs,
        'Reshape': no_macs,
        'Slice': no_macs,
        'Shape': no_macs,
        'Gather': no_macs,
        'ScatterND': no_macs,
        'Tile': no_macs,
        'Transpose': no_macs,
        'Sign': no_macs,
        'Squeeze': no_macs,
        'Unsqueeze': no_macs,
        'Split': no_macs,
        'Cast': no_macs,
        'Upsample': upsample_macs,
        'Resize': upsample_macs,
    }

    macs = 0
    unsupported_ops = set()
    
    # Lista di nodi del grafo con valori MAC
    graph_nodes = []

    for node in onnx_nodes:
        node_id = node.name if node.name else f"{node.op_type}_{len(graph_nodes)}"
        new_node = GraphNode(node_id, node.op_type)
        
        # Aggiungi input e output
        for input_name in node.input:
            new_node.add_input(input_name)
        
        for output_name in node.output:
            new_node.add_output(output_name)
        
        # Calcola MAC per questo nodo
        node_output_shape = output_shapes.get(node.output[0], []) if node.output else []
        node_mac = 0
        
        if node.op_type in mac_calculators:
            node_input_shape = None
            if len(node.input) > 0 and node.input[0] in output_shapes:
                node_input_shape = output_shapes[node.input[0]]
            
            # Verifica che l'input shape non sia None prima di calcolare le MAC
            if node_input_shape is not None:
                attrs = onnx_node_attributes_to_dict(node.attribute)
                node_mac = mac_calculators[node.op_type](node, node_input_shape, node_output_shape, attrs)
        else:
            # Per operazioni non supportate, conteggiamo comunque qualcosa
            node_mac = np.prod(node_output_shape) if node_output_shape else 10.0
            if node.op_type not in unsupported_ops:
                print(f"Unsupported op: {node.op_type}, using fallback: {node_mac} MACs")
                unsupported_ops.add(node.op_type)
        
        # Aggiungi il valore MAC al nodo
        new_node.set_mac_value(float(node_mac))
        macs += node_mac
        
        # Aggiungi il nodo alla lista
        graph_nodes.append(new_node)
    
    # Salva i nodi in un file CSV
    with open('graph_nodes.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['ID', 'OperationType', 'MACValue', 'Inputs', 'Outputs'])
        for node in graph_nodes:
            writer.writerow([
                node.id,
                node.op_type,
                node.mac_value,
                ','.join(node.inputs),
                ','.join(node.outputs)
            ])
    
    # Salva i nodi in un file JSON
    nodes_data = []
    for node in graph_nodes:
        nodes_data.append({
            'id': node.id,
            'op_type': node.op_type,
            'mac_value': float(node.mac_value),
            'inputs': node.inputs,
            'outputs': node.outputs
        })
    
    with open('graph_nodes.json', 'w') as f:
        json.dump(nodes_data, f, indent=2)
    
    # Crea un grafo NetworkX per visualizzazione
    G = nx.DiGraph()
    
    for node in graph_nodes:
        G.add_node(node.id, op_type=node.op_type, mac=node.mac_value)
    
    # Aggiungi archi basati su input/output
    for node in graph_nodes:
        for output in node.outputs:
            for target_node in graph_nodes:
                if output in target_node.inputs:
                    G.add_edge(node.id, target_node.id)
    
    # Visualizza il grafo
    plt.figure(figsize=(12, 10))
    pos = nx.spring_layout(G)
    
    # Colora e dimensiona i nodi in base ai valori MAC
    node_colors = []
    node_sizes = []
    
    max_mac = max([node.mac_value for node in graph_nodes]) if graph_nodes else 1
    
    for node in graph_nodes:
        relative_size = node.mac_value / max_mac if max_mac > 0 else 0.1
        node_colors.append(relative_size)
        node_sizes.append(1000 + 2000 * relative_size)
    
    nx.draw(G, pos, with_labels=True, 
            node_color=node_colors, 
            node_size=node_sizes,
            cmap=plt.cm.Blues,
            font_size=8, font_weight='bold')
    
    plt.savefig('graph_visualization.png')
    
    print(f"Totale MAC: {macs}")
    print(f"Nodi trovati: {len(graph_nodes)}")
    print("File generati: graph_nodes.csv, graph_nodes.json, graph_visualization.png")
    
    return macs, graph_nodes

def main():
    # Caricare il modello ONNX
    model_path = "simple_dnn.onnx"
    onnx_model = onnx.load(model_path)

    # Estrarre il grafo del modello
    graph = onnx_model.graph
    onnx_weights = graph.initializer  

    # Calcola MAC e crea la lista di nodi
    macs, graph_nodes = calculate_macs(onnx_model)
    
    # Stampa informazioni sui nodi
    print("\nDettagli dei nodi:")
    for node in graph_nodes:
        print(f"Nodo: {node.id}, Tipo: {node.op_type}, MAC: {node.mac_value}")

if __name__ == "__main__":
    main()