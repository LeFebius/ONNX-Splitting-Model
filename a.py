import onnx


model_path = "simple_dnn.onnx"  
model = onnx.load(model_path)


for node in model.graph.node:
    print(f"Nodo: {node.name}, Tipo: {node.op_type}")
    for input_name in node.input:
        print(f"  Entrada: {input_name}")
    for output_name in node.output:
        print(f"  Salida: {output_name}")
for initializer in model.graph.initializer:
    print(f"Nombre: {initializer.name}, Forma: {initializer.dims}")
