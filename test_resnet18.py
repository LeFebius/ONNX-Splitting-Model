import torch
import torchvision.models as models
import torch.onnx
from splitModel import test_model

def create_resnet18_onnx():
    """Crea ResNet-18 ONNX"""
    print("Creando ResNet-18...")
    
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.eval()
    
    dummy_input = torch.randn(1, 3, 224, 224)
    onnx_file = "resnet18.onnx"
    
    torch.onnx.export(
        model, 
        dummy_input, 
        onnx_file,
        input_names=["input"], 
        output_names=["output"], 
        opset_version=11
    )
    
    print(f"ResNet-18 salvato: {onnx_file}")
    return onnx_file

def test_resnet18():
    """Test completo ResNet-18"""
    print("Testing ResNet-18 con il pipeline...")
    
    # 1. Crea ONNX
    onnx_file = create_resnet18_onnx()
    
    # 2. Usa la funzione di test esistente
    test_model(onnx_file, "resnet18")
    
    print("Test ResNet-18 completato!")
    print("Ora esegui: python3 partizione.py")

if __name__ == "__main__":
    test_resnet18()