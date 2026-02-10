import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Circle, FancyBboxPatch, ConnectionPatch
import numpy as np

plt.style.use('default')

# Configurazione colori moderni
colors = {
    'input': '#2980b9',      # Blu per input
    'output': '#27ae60',     # Verde per output  
    'node': '#e74c3c',       # Rosso per nodo originale
    'dummy': '#9b59b6',      # Viola per nodi fittizi
    'weight': '#f39c12',     # Arancione per pesi
    'edge': '#34495e',       # Grigio scuro per archi
    'edge_noweight': '#95a5a6',  # Grigio chiaro per archi senza peso
    'text': '#2c3e50'        # Grigio scuro per testo
}

def create_case_visualization(case_num, title, description):
    """Crea una visualizzazione accurata per ogni caso"""
    fig, ax = plt.subplots(1, 1, figsize=(10, 7))
    fig.patch.set_facecolor('white')
    
    # Configurazione assi - spazio più compatto
    ax.set_xlim(-2.5, 2.5)
    ax.set_ylim(-1.5, 1.5)
    ax.set_aspect('equal')
    ax.axis('off')
    
    # Rimuovo il titolo - sarà nella caption LaTeX
    
    def draw_node(x, y, label, color, size=0.18, is_dummy=False):
        # Stile diverso per nodi fittizi
        if is_dummy:
            style = '--'
            alpha = 0.7
        else:
            style = '-'
            alpha = 0.9
            
        # Ombra
        shadow = Circle((x+0.03, y-0.03), size, color='gray', alpha=0.2, zorder=1)
        ax.add_patch(shadow)
        
        circle = Circle((x, y), size, color=color, alpha=alpha, zorder=3, 
                       linewidth=2, edgecolor='white', linestyle=style)
        ax.add_patch(circle)
        
        ax.text(x, y, label, ha='center', va='center', fontweight='bold', 
                fontsize=10, color='white', zorder=4)
        return circle
    
    def draw_edge(x1, y1, x2, y2, weight=None, has_weight=True, style='solid'):
        # Calcola punti di connessione
        dx, dy = x2 - x1, y2 - y1
        length = np.sqrt(dx**2 + dy**2)
        dx_norm, dy_norm = dx/length, dy/length
        
        start_x, start_y = x1 + 0.18 * dx_norm, y1 + 0.18 * dy_norm
        end_x, end_y = x2 - 0.18 * dx_norm, y2 - 0.18 * dy_norm
        
        # Colore basato su presenza peso
        edge_color = colors['edge'] if has_weight else colors['edge_noweight']
        linewidth = 2.5 if has_weight else 1.5
        
        arrow = patches.FancyArrowPatch((start_x, start_y), (end_x, end_y),
                                      connectionstyle="arc3,rad=0", 
                                      arrowstyle='->', mutation_scale=20,
                                      color=edge_color, linewidth=linewidth,
                                      linestyle=style, zorder=2,
                                      alpha=0.8 if not has_weight else 1.0)
        ax.add_patch(arrow)
        
        # Etichetta peso
        if weight:
            mid_x, mid_y = (start_x + end_x) / 2, (start_y + end_y) / 2
            bbox = dict(boxstyle="round,pad=0.3", facecolor=colors['weight'], 
                       alpha=0.9, edgecolor='white', linewidth=1.5)
            ax.text(mid_x, mid_y + 0.12, weight, ha='center', va='center', 
                   fontsize=11, fontweight='bold', color='white', bbox=bbox, zorder=5)
    
    # CASO 1: Nodo con Un Output (qualsiasi input → 1 output)
    if case_num == 1:
        draw_node(-1.5, 0.4, 'A', colors['input'])
        draw_node(-1.5, -0.4, 'B', colors['input'])
        draw_node(0, 0, 'N', colors['node'])
        draw_node(1.5, 0, 'C', colors['output'])
        
        # Archi entranti senza peso
        draw_edge(-1.5, 0.4, 0, 0, has_weight=False)
        draw_edge(-1.5, -0.4, 0, 0, has_weight=False)
        # Arco uscente con peso trasferito
        draw_edge(0, 0, 1.5, 0, 'w', has_weight=True)
        
        ax.text(0, -0.4, '(peso = w)', ha='center', va='center', fontsize=9, 
               color=colors['text'], style='italic')
    
    # CASO 2: Nodo con Un Input e Molteplici Output
    elif case_num == 2:
        draw_node(-1.5, 0, 'A', colors['input'])
        draw_node(0, 0, 'N', colors['node'])
        draw_node(1.5, 0.4, 'B', colors['output'])
        draw_node(1.5, -0.4, 'C', colors['output'])
        
        # Arco entrante con peso trasferito
        draw_edge(-1.5, 0, 0, 0, 'w', has_weight=True)
        # Archi uscenti senza peso
        draw_edge(0, 0, 1.5, 0.4, has_weight=False)
        draw_edge(0, 0, 1.5, -0.4, has_weight=False)
        
        ax.text(0, -0.4, '(peso = w)', ha='center', va='center', fontsize=9, 
               color=colors['text'], style='italic')
    
    # CASO 3: Nodo Sorgente (0 input → multipli output)
    elif case_num == 3:
        draw_node(-1.5, 0, 'dummy', colors['dummy'], is_dummy=True)
        draw_node(0, 0, 'N', colors['node'])
        draw_node(1.5, 0.4, 'A', colors['output'])
        draw_node(1.5, -0.4, 'B', colors['output'])
        
        # Arco dal nodo fittizio con peso
        draw_edge(-1.5, 0, 0, 0, 'w', has_weight=True)
        # Archi uscenti senza peso
        draw_edge(0, 0, 1.5, 0.4, has_weight=False)
        draw_edge(0, 0, 1.5, -0.4, has_weight=False)
        
        ax.text(-1.5, -0.4, '(nodo fittizio)', ha='center', va='center', fontsize=8, 
               color=colors['dummy'], style='italic')
        ax.text(0, -0.4, '(peso = w)', ha='center', va='center', fontsize=9, 
               color=colors['text'], style='italic')
    
    # CASO 4: Nodo Complesso (multipli input → multipli output)
    elif case_num == 4:
        draw_node(-2, 0.3, 'A', colors['input'])
        draw_node(-2, -0.3, 'B', colors['input'])
        draw_node(-0.7, 0, 'N₁', colors['dummy'], is_dummy=True)
        draw_node(0.7, 0, 'N₂', colors['dummy'], is_dummy=True)
        draw_node(2, 0.3, 'C', colors['output'])
        draw_node(2, -0.3, 'D', colors['output'])
        
        # Archi entranti senza peso
        draw_edge(-2, 0.3, -0.7, 0, has_weight=False)
        draw_edge(-2, -0.3, -0.7, 0, has_weight=False)
        # Arco centrale con peso
        draw_edge(-0.7, 0, 0.7, 0, 'w', has_weight=True)
        # Archi uscenti senza peso
        draw_edge(0.7, 0, 2, 0.3, has_weight=False)
        draw_edge(0.7, 0, 2, -0.3, has_weight=False)
        
        ax.text(-0.7, -0.35, '(fittizio)', ha='center', va='center', fontsize=8, 
               color=colors['dummy'], style='italic')
        ax.text(0.7, -0.35, '(fittizio)', ha='center', va='center', fontsize=8, 
               color=colors['dummy'], style='italic')
    
    # CASO 5: Nodo con Un Input Senza Output
    elif case_num == 5:
        draw_node(-1.5, 0, 'A', colors['input'])
        draw_node(0, 0, 'N', colors['node'])
        
        # Arco entrante con peso trasferito
        draw_edge(-1.5, 0, 0, 0, 'w', has_weight=True)
        
        ax.text(0, -0.4, '(peso = w)', ha='center', va='center', fontsize=9, 
               color=colors['text'], style='italic')
        ax.text(0.8, 0, 'Fine flusso', ha='left', va='center', fontsize=10, 
               color=colors['text'], style='italic')
    
    # CASO 6: Nodo Finale (multipli input → 0 output)
    elif case_num == 6:
        draw_node(-1.5, 0.3, 'A', colors['input'])
        draw_node(-1.5, -0.3, 'B', colors['input'])
        draw_node(0, 0, 'N', colors['node'])
        draw_node(1.5, 0, 'dummy', colors['dummy'], is_dummy=True)
        
        # Archi entranti senza peso
        draw_edge(-1.5, 0.3, 0, 0, has_weight=False)
        draw_edge(-1.5, -0.3, 0, 0, has_weight=False)
        # Arco verso nodo fittizio con peso
        draw_edge(0, 0, 1.5, 0, 'w', has_weight=True)
        
        ax.text(0, -0.4, '(peso = w)', ha='center', va='center', fontsize=9, 
               color=colors['text'], style='italic')
        ax.text(1.5, -0.4, '(nodo fittizio)', ha='center', va='center', fontsize=8, 
               color=colors['dummy'], style='italic')
    
    # Rimuovo la descrizione - sarà nella caption LaTeX
    
    plt.tight_layout()
    plt.savefig(f'caso_{case_num}_pulito.png', dpi=300, bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    plt.close()

# Definizioni corrette basate sulla tesi
cases = [
    (1, "Caso 1: Nodo con Un Output", 
     "Qualsiasi numero di input → 1 output. Il peso viene trasferito all'arco uscente."),
    
    (2, "Caso 2: Nodo con Un Input e Molteplici Output", 
     "1 input → multipli output. Il peso viene trasferito all'arco entrante."),
    
    (3, "Caso 3: Nodo Sorgente", 
     "0 input → multipli output. Viene introdotto un nodo fittizio precedente."),
    
    (4, "Caso 4: Nodo Complesso", 
     "Multipli input → multipli output. Due nodi fittizi collegati da arco pesato centrale."),
    
    (5, "Caso 5: Nodo con Un Input Senza Output", 
     "1 input → 0 output. Il peso viene trasferito all'arco entrante."),
    
    (6, "Caso 6: Nodo Finale", 
     "Multipli input → 0 output. Viene introdotto un nodo fittizio successivo.")
]

print("🎨 Generando visualizzazioni pulite (solo diagrammi)...")
for case_num, title, desc in cases:
    create_case_visualization(case_num, title, desc)
    print(f"✅ Caso {case_num} → caso_{case_num}_pulito.png")

# Crea versione combinata
print("\n🔄 Creando versione combinata corretta...")

fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.patch.set_facecolor('white')
fig.suptitle('Regole di Trasferimento Pesi: 6 Casi Topologici Corretti', 
             fontsize=20, fontweight='bold', y=0.95, color=colors['text'])

# Replica la logica per la versione combinata (più compatta)
for idx, (case_num, title, desc) in enumerate(cases):
    row, col = idx // 3, idx % 3
    ax = axes[row, col]
    
    ax.set_xlim(-2, 2)
    ax.set_ylim(-1.2, 1.5)
    ax.set_aspect('equal')
    ax.axis('off')
    
    # Titolo compatto
    ax.text(0, 1.2, f"Caso {case_num}", ha='center', va='center', 
           fontsize=14, fontweight='bold', color=colors['text'])
    
    def draw_compact_node(x, y, label, color, size=0.12, is_dummy=False):
        style = '--' if is_dummy else '-'
        alpha = 0.7 if is_dummy else 0.9
        
        circle = Circle((x, y), size, color=color, alpha=alpha, zorder=3, 
                       linewidth=1.5, edgecolor='white', linestyle=style)
        ax.add_patch(circle)
        ax.text(x, y, label, ha='center', va='center', fontweight='bold', 
                fontsize=8, color='white', zorder=4)
    
    def draw_compact_edge(x1, y1, x2, y2, weight=None, has_weight=True):
        dx, dy = x2 - x1, y2 - y1
        length = np.sqrt(dx**2 + dy**2)
        dx_norm, dy_norm = dx/length, dy/length
        
        start_x, start_y = x1 + 0.12 * dx_norm, y1 + 0.12 * dy_norm
        end_x, end_y = x2 - 0.12 * dx_norm, y2 - 0.12 * dy_norm
        
        edge_color = colors['edge'] if has_weight else colors['edge_noweight']
        linewidth = 2 if has_weight else 1
        
        arrow = patches.FancyArrowPatch((start_x, start_y), (end_x, end_y),
                                      arrowstyle='->', mutation_scale=12,
                                      color=edge_color, linewidth=linewidth, 
                                      zorder=2, alpha=0.8 if not has_weight else 1.0)
        ax.add_patch(arrow)
        
        if weight:
            mid_x, mid_y = (start_x + end_x) / 2, (start_y + end_y) / 2
            ax.text(mid_x, mid_y + 0.08, weight, ha='center', va='center', 
                   fontsize=7, fontweight='bold', color=colors['weight'],
                   bbox=dict(boxstyle="round,pad=0.15", facecolor='white', 
                            edgecolor=colors['weight'], linewidth=1))
    
    # Disegna caso specifico (versione compatta)
    if case_num == 1:
        draw_compact_node(-1, 0.25, 'A', colors['input'])
        draw_compact_node(-1, -0.25, 'B', colors['input'])
        draw_compact_node(0, 0, 'N', colors['node'])
        draw_compact_node(1, 0, 'C', colors['output'])
        draw_compact_edge(-1, 0.25, 0, 0, has_weight=False)
        draw_compact_edge(-1, -0.25, 0, 0, has_weight=False)
        draw_compact_edge(0, 0, 1, 0, 'w', has_weight=True)
        
    elif case_num == 2:
        draw_compact_node(-1, 0, 'A', colors['input'])
        draw_compact_node(0, 0, 'N', colors['node'])
        draw_compact_node(1, 0.25, 'B', colors['output'])
        draw_compact_node(1, -0.25, 'C', colors['output'])
        draw_compact_edge(-1, 0, 0, 0, 'w', has_weight=True)
        draw_compact_edge(0, 0, 1, 0.25, has_weight=False)
        draw_compact_edge(0, 0, 1, -0.25, has_weight=False)
        
    elif case_num == 3:
        draw_compact_node(-1, 0, 'D', colors['dummy'], is_dummy=True)
        draw_compact_node(0, 0, 'N', colors['node'])
        draw_compact_node(1, 0.25, 'A', colors['output'])
        draw_compact_node(1, -0.25, 'B', colors['output'])
        draw_compact_edge(-1, 0, 0, 0, 'w', has_weight=True)
        draw_compact_edge(0, 0, 1, 0.25, has_weight=False)
        draw_compact_edge(0, 0, 1, -0.25, has_weight=False)
        
    elif case_num == 4:
        draw_compact_node(-1.3, 0.2, 'A', colors['input'])
        draw_compact_node(-1.3, -0.2, 'B', colors['input'])
        draw_compact_node(-0.4, 0, 'N₁', colors['dummy'], is_dummy=True)
        draw_compact_node(0.4, 0, 'N₂', colors['dummy'], is_dummy=True)
        draw_compact_node(1.3, 0.2, 'C', colors['output'])
        draw_compact_node(1.3, -0.2, 'D', colors['output'])
        draw_compact_edge(-1.3, 0.2, -0.4, 0, has_weight=False)
        draw_compact_edge(-1.3, -0.2, -0.4, 0, has_weight=False)
        draw_compact_edge(-0.4, 0, 0.4, 0, 'w', has_weight=True)
        draw_compact_edge(0.4, 0, 1.3, 0.2, has_weight=False)
        draw_compact_edge(0.4, 0, 1.3, -0.2, has_weight=False)
        
    elif case_num == 5:
        draw_compact_node(-1, 0, 'A', colors['input'])
        draw_compact_node(0, 0, 'N', colors['node'])
        draw_compact_edge(-1, 0, 0, 0, 'w', has_weight=True)
        
    elif case_num == 6:
        draw_compact_node(-1, 0.2, 'A', colors['input'])
        draw_compact_node(-1, -0.2, 'B', colors['input'])
        draw_compact_node(0, 0, 'N', colors['node'])
        draw_compact_node(1, 0, 'D', colors['dummy'], is_dummy=True)
        draw_compact_edge(-1, 0.2, 0, 0, has_weight=False)
        draw_compact_edge(-1, -0.2, 0, 0, has_weight=False)
        draw_compact_edge(0, 0, 1, 0, 'w', has_weight=True)

# Legenda aggiornata
legend_text = "🔵 Input  🔴 Nodo originale  🟢 Output  🟣 Nodo fittizio  🟠 Peso  ─ Arco senza peso"
fig.text(0.5, 0.02, legend_text, ha='center', fontsize=12, color=colors['text'])

plt.tight_layout()
plt.subplots_adjust(top=0.9, bottom=0.08)
plt.savefig('6_casi_topologici_puliti.png', dpi=300, bbox_inches='tight', 
            facecolor='white', edgecolor='none')
plt.close()

print("✅ Versione combinata pulita → 6_casi_topologici_puliti.png")

print("\n🎯 File generati (versione pulita per LaTeX):")
print("   - caso_1_pulito.png → caso_6_pulito.png (singoli)")
print("   - 6_casi_topologici_puliti.png (combinata)")
print("\n🎨 Caratteristiche:")
print("   ✓ Solo diagrammi (no titoli/descrizioni)")
print("   ✓ Perfetti per caption LaTeX")
print("   ✓ Spazio ottimizzato")
print("   ✓ Pronto per inserimento in tesi")