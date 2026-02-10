import torch
from torchvision.models import resnet152, ResNet152_Weights

# Old weights with accuracy 76.130%
model = resnet152(weights=ResNet152_Weights.IMAGENET1K_V1)

# Using pretrained weights:
resnet152(weights="IMAGENET1K_V1")
resnet152(pretrained=True)  # deprecated
resnet152(True)  # deprecated

# Using no weights:
resnet152(weights=None)
resnet152()
resnet152(pretrained=False)  # deprecated
resnet152(False)  # deprecated

# Initialize the Weight Transforms
weights = ResNet152_Weights.DEFAULT
preprocess = weights.transforms()

# Apply it to the input image
#img_transformed = preprocess(img)

# Initialize model
weights = ResNet152_Weights.DEFAULT
model = resnet152(weights=weights) 

# Set model to eval mode
model.eval()


torch.save(model.state_dict(), "resnet152_dnn.pth")


# Dati di input dummy per dimensionare il modello
dummy_input = torch.randn(1, 3, 224, 224)

# Esportazione in formato ONNX
torch.onnx.export(
    model,                # Modello PyTorch
    dummy_input,          # Input fittizio
    "resnet152_dnn.onnx",    # Nome del file esportato
    input_names=["input"], 
    output_names=["output"],
    dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    opset_version=11
)