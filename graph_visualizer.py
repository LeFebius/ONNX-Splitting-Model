import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from typing import Dict, List, Tuple, Optional

class GraphVisualizer:
    
    def __init__(self):
        # Colori distinti e vivaci per i casi
        self.case_colors = {
            'Caso 1': '#FF3366',  # Rosso vivace
            'Caso 2': '#3366FF',  # Blu vivace  
            'Caso 3': '#33FF66',  # Verde vivace
            'Caso 4': '#FF9933',  # Arancione vivace
            'Caso 5': '#9933FF',  # Viola vivace
            'Caso 6': '#FF3399',  # Rosa vivace
            'Altri': '#666666'    # Grigio scuro
        }
        
        # Abbreviazioni per tipi di operazione ONNX
        self.op_abbreviations = {
            'Conv': 'Conv',
            'Relu': 'ReLU', 
            'Add': 'Add',
            'Mul': 'Mul',
            'MatMul': 'MM',
            'Gemm': 'Gemm',
            'BatchNormalization': 'BN',
            'MaxPool': 'Pool',
            'Concat': 'Cat',
            'Reshape': 'Rsh',
            'Transpose': 'Tsp',
            'Flatten': 'Flat',
            'Dropout': 'Drop'
        }
    
    def create_hierarchical_layout(self, graph, title="Grafo"):
        
        # Trova nodi di input (senza predecessori)
        input_nodes = [n for n in graph.nodes() if graph.in_degree(n) == 0]
        if not input_nodes:
            # Se non ci sono nodi di input, prendi quelli con meno predecessori
            min_in_degree = min(graph.in_degree(n) for n in graph.nodes())
            input_nodes = [n for n in graph.nodes() if graph.in_degree(n) == min_in_degree]
        
        # Calcola i livelli usando BFS
        levels = {}
        visited = set()
        queue = [(node, 0) for node in input_nodes]
        
        for node in input_nodes:
            levels[node] = 0
            visited.add(node)
        
        while queue:
            node, level = queue.pop(0)
            
            for successor in graph.successors(node):
                if successor not in visited:
                    levels[successor] = level + 1
                    visited.add(successor)
                    queue.append((successor, level + 1))
                else:
                    # Se il nodo è già stato visitato, prendi il livello massimo
                    levels[successor] = max(levels[successor], level + 1)
        
        # Organizza nodi per livello
        level_nodes = {}
        for node, level in levels.items():
            if level not in level_nodes:
                level_nodes[level] = []
            level_nodes[level].append(node)
        
        # Crea posizioni
        pos = {}
        max_level = max(level_nodes.keys()) if level_nodes else 0
        
        for level, nodes in level_nodes.items():
            num_nodes = len(nodes)
            if num_nodes == 1:
                y_positions = [0.0]
            else:
                y_positions = np.linspace(-1.0, 1.0, num_nodes)
            
            # X position basata sul livello (da sinistra a destra)
            x = (level / max_level) * 4.0 if max_level > 0 else 0.0
            
            for i, node in enumerate(nodes):
                pos[node] = (x, y_positions[i])
        
        print(f"Layout gerarchico creato per {title}: {len(level_nodes)} livelli, {len(pos)} nodi")
        return pos
    
    def get_smart_node_name(self, node_name, graph=None, nx_to_onnx=None):
        """
        Crea un nome abbreviato intelligente per i nodi che preserva l'informazione importante.
        """
        node_str = str(node_name)
        
        # Gestisci nodi dummy
        if any(suffix in node_str for suffix in ['_pre', '_post', '_in', '_out']):
            base_name = node_str.split('_')[0]
            suffix = node_str.split('_')[-1]
            base_smart = self.get_smart_node_name(base_name, graph, nx_to_onnx)
            return f"{base_smart}_{suffix}"
        
        # Cerca il tipo di operazione nel nome del nodo
        # Estrai il tipo di operazione dai nodi ONNX
        if nx_to_onnx and node_name in nx_to_onnx:
            onnx_node = nx_to_onnx[node_name]
            op_type = onnx_node.op_type
            
            op_short = self.op_abbreviations.get(op_type, op_type[:4])
            
            # Aggiungi un numero se ci sono più nodi dello stesso tipo
            if graph:
                node_count = sum(1 for n in graph.nodes() 
                               if n in nx_to_onnx and nx_to_onnx[n].op_type == op_type)
                
                if node_count > 1:
                    # Trova l'indice di questo nodo tra quelli dello stesso tipo
                    same_type_nodes = [n for n in graph.nodes() 
                                     if n in nx_to_onnx and nx_to_onnx[n].op_type == op_type]
                    try:
                        idx = same_type_nodes.index(node_name) + 1
                        return f"{op_short}{idx}"
                    except ValueError:
                        return f"{op_short}?"
                else:
                    return op_short
            else:
                return op_short
        
        # Fallback per nodi senza informazioni ONNX
        if '/' in node_str:
            # Estrai la parte più significativa dopo l'ultimo /
            parts = node_str.split('/')
            last_part = parts[-1]
            
            # Cerca patterns comuni
            if 'conv' in last_part.lower():
                return 'Conv'
            elif 'relu' in last_part.lower():
                return 'ReLU'
            elif 'add' in last_part.lower():
                return 'Add'
            elif 'mul' in last_part.lower():
                return 'Mul'
            elif 'pool' in last_part.lower():
                return 'Pool'
            elif 'bn' in last_part.lower() or 'batch' in last_part.lower():
                return 'BN'
            elif 'gemm' in last_part.lower():
                return 'Gemm'
            else:
                # Usa le prime lettere significative
                clean_part = ''.join(c for c in last_part if c.isalnum())
                return clean_part[:4] if len(clean_part) > 4 else clean_part
        else:
            # Nome semplice senza /
            clean_name = ''.join(c for c in node_str if c.isalnum())
            return clean_name[:5] if len(clean_name) > 5 else clean_name
    
    def visualize_transformation_graphs(self, original_graph, transformed_graph, 
                                      case_counts, identify_case_func, 
                                      nx_to_onnx=None, filename_prefix="graph"):
        """
        Visualizza i grafi originale e trasformato con layout gerarchico personalizzato.
        """
        
        # Crea layout gerarchici personalizzati
        pos_original = self.create_hierarchical_layout(original_graph, "grafo originale")
        pos_transformed = self.create_hierarchical_layout(transformed_graph, "grafo trasformato")
        
        # SCALATURA PER ALEXNET - Aumenta le distanze per evitare sovrapposizioni
        scale_factor = 6.5  # Aumenta le distanze del 500%
        pos_original = {k: (v[0]*scale_factor, v[1]*scale_factor) for k, v in pos_original.items()}
        pos_transformed = {k: (v[0]*scale_factor, v[1]*scale_factor) for k, v in pos_transformed.items()}
        
        # Determina se è un grafo complesso per adattare parametri
        total_nodes = len(original_graph.nodes()) + len(transformed_graph.nodes())
        is_complex = total_nodes > 15
        
        # Parametri adattivi
        if is_complex:
            figsize = (32, 18)  # Figure finale ottimizzata
            font_size = 11      # Font leggermente più grande
            node_size_base = 2800  # Nodi leggermente più grandi
            arrow_size = 28     # Frecce più visibili
        else:
            figsize = (16, 10)
            font_size = 12
            node_size_base = 3000
            arrow_size = 30
        
        # Configura figure separate per massima chiarezza
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize)
        
        # ===== GRAFO ORIGINALE (in alto) =====
        ax1.set_title("Grafo Originale - Pesi sui Nodi", 
                      fontsize=18, fontweight='bold', pad=20)
        ax1.axis('off')
        
        # Disegna nodi originali
        for node in original_graph.nodes():
            case = identify_case_func(node)
            color = self.case_colors.get(case, '#666666')
            weight = original_graph.nodes[node].get('weight', 0)
            size = max(node_size_base, node_size_base + weight * 15)
            
            nx.draw_networkx_nodes(original_graph, pos_original,
                                 nodelist=[node],
                                 node_color=color,
                                 node_size=size,
                                 alpha=0.9,
                                 ax=ax1,
                                 edgecolors='black',
                                 linewidths=2)
        
        # Archi originali
        nx.draw_networkx_edges(original_graph, pos_original,
                             edge_color='#2C3E50',
                             arrows=True,
                             arrowsize=arrow_size,
                             arrowstyle='-|>',
                             width=3.0,  # Archi leggermente più spessi
                             alpha=0.85,  # Leggermente più opachi
                             ax=ax1)
        
        # Etichette originali con nomi intelligenti
        labels_orig = {}
        for node in original_graph.nodes():
            weight = original_graph.nodes[node].get('weight', 0)
            short_name = self.get_smart_node_name(node, original_graph, nx_to_onnx)
            labels_orig[node] = f"{short_name}\n[{weight:.0f}]"
        
        nx.draw_networkx_labels(original_graph, pos_original, labels_orig,
                              font_size=font_size,
                              font_weight='bold',
                              bbox=dict(facecolor='white', alpha=0.95,  # Più opaco
                                       boxstyle='round,pad=0.4',  # Più padding
                                       edgecolor='black', linewidth=1.5),  # Bordo più definito
                              ax=ax1)
        
        # ===== GRAFO TRASFORMATO (in basso) =====
        ax2.set_title("Grafo Trasformato - Pesi sugli Archi", 
                      fontsize=18, fontweight='bold', pad=20)
        ax2.axis('off')
        
        # Identifica nodi dummy
        dummy_nodes = [n for n in transformed_graph.nodes() 
                      if any(suffix in str(n) for suffix in ['_pre', '_post', '_in', '_out'])]
        regular_nodes = [n for n in transformed_graph.nodes() if n not in dummy_nodes]
        
        # Disegna nodi regolari
        nx.draw_networkx_nodes(transformed_graph, pos_transformed,
                             nodelist=regular_nodes,
                             node_color='#E8F4FD',
                             node_size=node_size_base,
                             alpha=0.9,
                             ax=ax2,
                             edgecolors='#34495E',
                             linewidths=2)
        
        # Disegna nodi dummy
        if dummy_nodes:
            nx.draw_networkx_nodes(transformed_graph, pos_transformed,
                                 nodelist=dummy_nodes,
                                 node_color='#FFD700',
                                 node_size=node_size_base * 0.8,
                                 alpha=0.95,
                                 ax=ax2,
                                 edgecolors='#E67E22',
                                 linewidths=2,
                                 node_shape='D')
        
        # Separa archi con peso da quelli senza
        weighted_edges = []
        unweighted_edges = []
        edge_weights = {}
        
        for source, target, data in transformed_graph.edges(data=True):
            weight = data.get('weight', 0)
            if weight > 0:
                weighted_edges.append((source, target))
                edge_weights[(source, target)] = weight
            else:
                unweighted_edges.append((source, target))
        
        # Archi senza peso
        if unweighted_edges:
            nx.draw_networkx_edges(transformed_graph, pos_transformed,
                                 edgelist=unweighted_edges,
                                 width=2.0,
                                 edge_color='#BDC3C7',
                                 arrows=True,
                                 arrowsize=arrow_size * 0.8,
                                 arrowstyle='-|>',
                                 alpha=0.6,
                                 ax=ax2)
        
        # Archi con peso
        if weighted_edges:
            max_weight = max(edge_weights.values()) if edge_weights else 1
            for edge in weighted_edges:
                weight = edge_weights[edge]
                width = 3.0 + (weight / max_weight) * 6.0
                
                nx.draw_networkx_edges(transformed_graph, pos_transformed,
                                     edgelist=[edge],
                                     width=width,
                                     edge_color='#E74C3C',
                                     arrows=True,
                                     arrowsize=arrow_size,
                                     arrowstyle='-|>',
                                     alpha=0.9,
                                     ax=ax2)
        
        # Etichette nodi trasformati con nomi intelligenti
        labels_trans = {}
        for node in transformed_graph.nodes():
            short_name = self.get_smart_node_name(node, original_graph, nx_to_onnx)
            labels_trans[node] = short_name
        
        nx.draw_networkx_labels(transformed_graph, pos_transformed, labels_trans,
                              font_size=font_size,
                              font_weight='bold',
                              bbox=dict(facecolor='white', alpha=0.95,  # Più opaco
                                       boxstyle='round,pad=0.4',  # Più padding
                                       edgecolor='black', linewidth=1.5),  # Bordo più definito
                              ax=ax2)
        
        # Etichette pesi sugli archi - SEMPRE mostrate, adattate alla complessità
        if edge_weights:
            if is_complex:
                # Per reti complesse: solo pesi >= 5 (come prima)
                important_weights = {k: v for k, v in edge_weights.items() if v >= 5}
                label_font_size = 13  # Aumentato da 8
            else:
                # Per reti semplici: pesi >= 5 con font normale
                important_weights = {k: v for k, v in edge_weights.items() if v >= 5}
                label_font_size = font_size + 2  # Aumentato
            
            if important_weights:
                nx.draw_networkx_edge_labels(transformed_graph, pos_transformed,
                                           edge_labels={k: f"{v:.0f}" for k, v in important_weights.items()},
                                           font_size=label_font_size,
                                           font_color='black',  # NERO 
                                           font_weight='bold',
                                           bbox=dict(facecolor='white', alpha=0.95,  # Più opaco
                                                    boxstyle='round,pad=0.5',  # Più padding
                                                    edgecolor='black', linewidth=1.5),  # Bordo 
                                           ax=ax2)
        
        # ===== LEGENDA E STATISTICHE =====
        legend_elements = []
        for case, color in self.case_colors.items():
            count = case_counts.get(case, 0)
            if count > 0:
                legend_elements.append(plt.Line2D([0], [0], marker='o', color='w',
                                                markerfacecolor=color, markersize=15,
                                                markeredgecolor='black', markeredgewidth=2,
                                                label=f'{case} ({count} nodi)'))
        
        if dummy_nodes:
            legend_elements.append(plt.Line2D([0], [0], marker='D', color='w',
                                            markerfacecolor='#FFD700', markersize=15,
                                            markeredgecolor='#E67E22', markeredgewidth=2,
                                            label=f'Nodi dummy ({len(dummy_nodes)})'))
        
        legend_elements.append(plt.Line2D([0], [0], color='#E74C3C', lw=6,
                                        label='Archi con peso'))
        legend_elements.append(plt.Line2D([0], [0], color='#BDC3C7', lw=3,
                                        label='Archi senza peso'))
        
        # Posiziona legenda
        fig.legend(handles=legend_elements, loc='lower center', 
                  bbox_to_anchor=(0.5, 0.02), ncol=3, fontsize=12,
                  frameon=True, fancybox=True, shadow=True)
        
        # ===== STATISTICHE =====
        # total_orig_weight = sum(data.get('weight', 0) for _, data in original_graph.nodes(data=True))
        # total_trans_weight = sum(data.get('weight', 0) for _, _, data in transformed_graph.edges(data=True))
        
        # stats_text = f"""STATISTICHE TRASFORMAZIONE
        # • Nodi originali: {len(original_graph.nodes())}
        # • Nodi trasformati: {len(transformed_graph.nodes())}
        # • Archi originali: {len(original_graph.edges())}  
        # • Archi trasformati: {len(transformed_graph.edges())}
        # • Peso totale originale: {total_orig_weight:.0f}
        # • Peso totale trasformato: {total_trans_weight:.0f}
        # • Conservazione peso: {(total_trans_weight/total_orig_weight*100):.1f}%"""
        
        # plt.figtext(0.02, 0.98, stats_text, fontsize=13, 
        #             bbox=dict(facecolor='#E3F2FD', alpha=0.9, 
        #                      boxstyle='round,pad=0.8',
        #                      edgecolor='#1976D2', linewidth=2),
        #             verticalalignment='top', fontfamily='monospace')
        
        plt.tight_layout()
        plt.subplots_adjust(bottom=0.12, top=0.92, left=0.05, right=0.95)
        
        # Salva con alta risoluzione
        plt.savefig(f"{filename_prefix}.png", 
                    dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        print(f"\n Visualizzazione gerarchica salvata in {filename_prefix}.png")
        
        return "hierarchical_custom"