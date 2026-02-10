import onnx
import csv

# Caricare il modello ONNX
model_path = "simple_dnn.onnx"
onnx_model = onnx.load(model_path)


graph = onnx_model.graph


with open("nodes.csv", mode="w", newline="") as nodes_file:
    writer = csv.DictWriter(
        nodes_file, fieldnames=["ID", "Attributes", "FLOPS", "Parameters"]
    )
    writer.writeheader()
    for node in graph.node:
        # ID del nodo (nome)
        node_id = node.name if node.name else "Unnamed_Node"
        
        # Attributi del nodo
        attributes = {attr.name: onnx.helper.get_attribute_value(attr) for attr in node.attribute}
        
        # Stima semplificata dei FLOPS (potrebbe essere adattata in base all'operazione)
        flops = sum(len(attr) for attr in attributes.values() if isinstance(attr, (list, tuple)))
        
        # Stima del numero di parametri (placeholder, dato che ONNX non li specifica esplicitamente)
        num_params = len(node.input)

        writer.writerow({
            "ID": node_id,
            "Attributes": attributes,
            "FLOPS": flops,
            "Parameters": num_params
        })

# Creare il file degli archi
with open("edges.csv", mode="w", newline="") as edges_file:
    writer = csv.DictWriter(
        edges_file, fieldnames=["Source", "Target", "Attributes"]
    )
    writer.writeheader()
    for node in graph.node:
        for input_tensor in node.input:
            for output_tensor in node.output:
                writer.writerow({
                    "Source": input_tensor,
                    "Target": output_tensor,
                    "Attributes": "N/A"  
                })

print("File 'nodes.csv' e 'edges.csv' generati correttamente.")
