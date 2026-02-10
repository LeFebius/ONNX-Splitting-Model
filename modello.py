
import onnx
# Carica il modello da un file ONNX
model = onnx.load("simple_dnn.onnx")

# Verifica la struttura del modello
onnx.checker.check_model(model)
print(onnx.helper.printable_graph(model.graph))
