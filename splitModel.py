import torch
import torch.nn as nn
import torch.onnx
import os
import sys
from onnx_networkx import ONNXGraphWeightTransfer

def create_custom_model():
    """
    Creo un modello, in questo caso quello d'esempio(8nosi).
    """
    print("Creando il modello personalizzato...")
    
    class CustomModel(nn.Module):
        def __init__(self):
            super(CustomModel, self).__init__()
            # Dimensioni standard per tutti i nodi
            self.input_size = 4
            self.hidden_size = 8
            
            # Tutti i nodi hanno le stesse dimensioni
            self.node1 = nn.Linear(self.input_size, self.hidden_size)
            self.node2 = nn.Linear(self.hidden_size, self.hidden_size)
            self.node3 = nn.Linear(self.hidden_size, self.hidden_size)
            self.node4 = nn.Linear(self.hidden_size, self.hidden_size)
            self.node5 = nn.Linear(self.hidden_size, self.hidden_size)
            self.node6 = nn.Linear(self.hidden_size, self.hidden_size)
            self.node8 = nn.Linear(self.hidden_size, self.hidden_size)
            self.node7 = nn.Linear(self.hidden_size, self.hidden_size)  # Output finale
            
            self.relu = nn.ReLU()
        
        def forward(self, x):
            # Nodo 1 riceve l'input iniziale
            node1_out = self.relu(self.node1(x))
            
            # Nodi 2, 3, 4 ricevono tutti dal nodo 1
            node2_out = self.relu(self.node2(node1_out))
            node3_out = self.relu(self.node3(node1_out))
            node4_out = self.relu(self.node4(node1_out))
            
            # Nodo 5 riceve la somma degli output dai nodi 2, 3, 4
            node5_input = node2_out + node3_out + node4_out
            node5_out = self.relu(self.node5(node5_input))
            
            # Nodi 6 e 8 ricevono dal nodo 5
            node6_out = self.relu(self.node6(node5_out))
            node8_out = self.relu(self.node8(node5_out))
            
            # Nodo 7 riceve la somma dai nodi 6 e 8
            node7_input = node6_out + node8_out
            output = self.node7(node7_input)
            
            return output
    
    # Crea ed esporta il modello
    model = CustomModel()
    dummy_input = torch.randn(1, 4)
    onnx_file = "custom_model.onnx"
    
    torch.onnx.export(
        model,
        dummy_input,
        onnx_file,
        input_names=["input"],
        output_names=["output"],
        opset_version=11
    )
    
    print(f"Modello personalizzato creato e salvato in {onnx_file}")
    return onnx_file

def export_edges_csv(gwt, filename="edges.csv"):
    """Esporta edges.csv per partizione.py"""
    import pandas as pd
    
    edges_data = []
    for source, target, data in gwt.transformed_graph.edges(data=True):
        edges_data.append({
            'source': source,
            'target': target, 
            'weight': data.get('weight', 0)
        })
    
    df = pd.DataFrame(edges_data)
    df.to_csv(filename, index=False)
    print(f"Creato {filename} con {len(edges_data)} archi")

def test_model(onnx_file, output_prefix=None):
    """
    Testa un modello ONNX con la classe ONNXGraphWeightTransfer.
    """
    if not os.path.exists(onnx_file):
        print(f"Errore: Il file {onnx_file} non esiste.")
        return
    
    if output_prefix is None:
        output_prefix = os.path.splitext(os.path.basename(onnx_file))[0]
    
    print(f"\nTest del modello: {onnx_file}")
    print(f"Output prefix: {output_prefix}")
    
    # Carica e processa il modello
    gwt = ONNXGraphWeightTransfer(onnx_file)
    gwt.process_graph()
    
    # Visualizza e salva i risultati
    gwt.visualize_graphs(output_prefix)
    gwt.save_results(f"{output_prefix}_results.json")
    
    # NUOVO: Esporta edges.csv per partizionamento
    export_edges_csv(gwt, "edges.csv")
    
    print(f"\nTest completato con successo per {onnx_file}")
    print(f"Risultati salvati con prefisso: {output_prefix}")
    print("\n Per il partizionamento, eseguire: python3 partizione.py")

def main():
    """Gestione dei diversi modelli di test."""
    if len(sys.argv) > 1:
        command = sys.argv[1].lower()
        
        if command == "custom":
            # Testa il modello personalizzato (basato sul disegno)
            onnx_file = create_custom_model()
            test_model(onnx_file)
            
        elif command == "existing":
            # Testa un modello ONNX esistente
            if len(sys.argv) > 2:
                existing_file = sys.argv[2]
                test_model(existing_file)
            else:
                print("Errore:  Specificare il percorso del file ONNX esistente")
                print("Esempio: python splitModel.py existing modello.onnx")
                
        else:
            print(f"Comando sconosciuto: {command}")

if __name__ == "__main__":
    main()