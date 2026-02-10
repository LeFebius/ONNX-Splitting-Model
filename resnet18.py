import torch
from torchvision.models import resnet18, ResNet18_Weights

# Old weights with accuracy 76.130%
model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)

# Using pretrained weights:
resnet18(weights="IMAGENET1K_V1")
resnet18(pretrained=True)  # deprecated
resnet18(True)  # deprecated

# Using no weights:
resnet18(weights=None)
resnet18()
resnet18(pretrained=False)  # deprecated
resnet18(False)  # deprecated

# Initialize the Weight Transforms
weights = ResNet18_Weights.DEFAULT
preprocess = weights.transforms()

# Apply it to the input image
#img_transformed = preprocess(img)

# Initialize model
weights = ResNet18_Weights.DEFAULT
model = resnet18(weights=weights) 

# Set model to eval mode
model.eval()


torch.save(model.state_dict(), "chavarro_dnn.pth")


# Dati di input dummy per dimensionare il modello
dummy_input = torch.randn(1, 3, 224, 224)

# Esportazione in formato ONNX
torch.onnx.export(
    model,                # Modello PyTorch
    dummy_input,          # Input fittizio
    "chavarro_dnn.onnx",    # Nome del file esportato
    input_names=["input"], 
    output_names=["output"],
    dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    opset_version=11
)