import onnx
import networkx as nx
import matplotlib.pyplot as plt
import csv
import networkx as nx
from onnx_opcounter import calculate_params, calculate_macs
import json

# Caricare il modello ONNX
#model_path = "simple_dnn.onnx"
model_path = "chavarro_dnn.onnx"
onnx_model = onnx.load(model_path)
params = calculate_params(onnx_model)
macs = calculate_macs(onnx_model)
# Estrarre il grafo del modello
graph = onnx_model.graph
onnx_weights = graph.initializer  

# Creare un grafo diretto
G = nx.DiGraph()

# Aggiungere nodi al grafo
count = 0
for node in graph.node:
    node_id = node.name if node.name else "Unnamed_Node"
    G.add_node(node_id, attributes={attr.name: onnx.helper.get_attribute_value(attr) for attr in node.attribute})
    count = count + 1
print(count)    

# Stampa il numero di archi
# Aggiungere archi tra i nodi
# for node in graph.node:
#     for input_tensor in node.input:
#         for output_tensor in node.output:
#             G.add_edge(input_tensor, output_tensor)

for node in graph.node:
    for output_tensor in node.output:
        for node_input in graph.node:
            for inps in node_input.input: 
                if inps==output_tensor:
                    G.add_edge(node.name, node_input.name, label=inps)
                    
nx.write_edgelist(G, "simple_dnn.edgelist")
with open("simple_dnn.json", "w" ) as f:
    json.dump(nx.node_link_data(G), f)

# Visualizzazione del grafo 
fig=plt.figure()
nx.draw(G, with_labels=True, font_size=8, node_size=2000, node_color="skyblue", font_weight="bold")
#plt.show()
fig.savefig("first_graph.jpg")
# Dividere il grafo in sottografi, ad esempio, dividendo per tipo di operazione (può variare in base alla logica)


# Creare un sottografo per tipo di operazione 
subgraphs = {}
for node in graph.node:
    node_id = node.name if node.name else "Unnamed_Node"
    op_type = node.op_type
    if op_type not in subgraphs:
        subgraphs[op_type] = nx.DiGraph()
    subgraphs[op_type].add_node(node_id, attributes={attr.name: onnx.helper.get_attribute_value(attr) for attr in node.attribute})
    
    
    for input_tensor in node.input:
        for output_tensor in node.output:
            subgraphs[op_type].add_edge(input_tensor, output_tensor)

# Salvare ogni sottografo in un file (ad esempio, come CSV o PNG)
count = 0
for op_type, subgraph in subgraphs.items():  
    # Salvare il sottografo come CSV
    with open(f"subgraph_{op_type}.csv", mode="w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["Source", "Target", "Attributes"])
        writer.writeheader()
        for edge in subgraph.edges():
            writer.writerow({
                "Source": edge[0],
                "Target": edge[1],
                "Attributes": "N/A"  
            })
    
    # Visualizzazione del sottografo 
    nx.draw(subgraph, with_labels=True, font_size=8, node_size=2000, node_color="lightgreen", font_weight="bold")
    plt.title(f"Subgraph: {op_type}")
    plt.show()

print("Sottografi generati e salvati.")
