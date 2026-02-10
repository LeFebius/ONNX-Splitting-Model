import onnx
from transfer import transfer_and_remove_weights_in_onnx
from split import split_nodes_with_many_edges

def process_model(model_path, output_path, max_edges=4):
    # Carica il modello
    model = onnx.load(model_path)
    
    # Step 1: Trasferimento dei pesi dai nodi agli archi
    model_with_edge_weights = transfer_and_remove_weights_in_onnx(model)
    
    # Step 2: Splitting dei nodi con troppe connessioni
    final_model = split_nodes_with_many_edges(model_with_edge_weights, max_edges)
    
    # Salva il modello finale
    onnx.save(final_model, output_path)
    
    print(f"Modello elaborato salvato in: {output_path}")

if __name__ == "__main__":
    process_model("simple_dnn.onnx", "processed_model.onnx")