import torch.nn as nn
import torch
import onnx
from onnxruntime.transformers.fusion_options import FusionOptions
from onnxruntime.transformers.onnx_model import OnnxModel
from torchsummary import summary

class SimpleDNN(nn.Module):
    def __init__(self):
        super(SimpleDNN, self).__init__()
        self.fc1 = nn.Linear(4, 8) 
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(8, 2)
    
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x
model = SimpleDNN()
summary(model, (1,4))
torch.save(model.state_dict(), "simple_dnn.pth")


# Dati di input dummy per dimensionare il modello
dummy_input = torch.randn(1, 4)

# Esportazione in formato ONNX
torch.onnx.export(
    model,                # Modello PyTorch
    dummy_input,          # Input fittizio
    "simple_dnn.onnx",    # Nome del file esportato
    input_names=["input"], 
    output_names=["output"],
    #dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    opset_version=11
  
)
# Carica il modello ONNX
#model_path = "simple_dnn.onnx"

# Calcola le FLOPS
#flops_info = model_analysis.calculate_flops(model_path)        #da togliere
#print("FLOPS Totali:", flops_info.total_flops)

