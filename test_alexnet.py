import torch
import torchvision.models as models
import torch.onnx
from splitModel import test_model

def create_alexnet_onnx():
    """Crea AlexNet ONNX"""
    print("Creando AlexNet...")
    
    model = models.alexnet(weights=models.AlexNet_Weights.IMAGENET1K_V1)
    model.eval()
    
    dummy_input = torch.randn(1, 3, 224, 224)
    onnx_file = "alexnet.onnx"
    
    torch.onnx.export(
        model, 
        dummy_input, 
        onnx_file,
        input_names=["input"], 
        output_names=["output"], 
        opset_version=11
    )
    
    print(f"AlexNet salvato: {onnx_file}")
    return onnx_file

def test_alexnet():
    """Test completo AlexNet"""
    print("Testing AlexNet con il pipeline...")
    
    # 1. Crea ONNX
    onnx_file = create_alexnet_onnx()
    
    # 2. Usa la funzione di test esistente
    test_model(onnx_file, "alexnet")
    
    print("Test AlexNet completato!")
    print("Ora esegui: python3 partizione.py")

if __name__ == "__main__":
    test_alexnet()