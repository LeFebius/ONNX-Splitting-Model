import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch
import numpy as np

# Configurazione della figura - LEGGERMENTE PIU' GRANDE
fig, ax = plt.subplots(1, 1, figsize=(20, 9))
ax.set_xlim(0, 16)
ax.set_ylim(0, 6.5)
ax.axis('off')

# STEP 1: Codice PyTorch
code_box = FancyBboxPatch((0.5, 3.2), 4.2, 2.6, 
                         boxstyle="round,pad=0.15", 
                         facecolor='#1e293b', 
                         edgecolor='#475569', 
                         linewidth=2)
ax.add_patch(code_box)

ax.text(2.6, 5.3, 'Codice PyTorch', ha='center', va='center', 
        fontsize=20, fontweight='bold', color='white')

code_lines = [
    'class SimpleDNN:',
    '  def __init__(self):',
    '    self.fc1 = Linear(4,8)',
    '    self.relu = ReLU()',
    '    self.fc2 = Linear(8,2)'
]

for i, line in enumerate(code_lines):
    ax.text(0.8, 4.8 - i*0.25, line, ha='left', va='center', 
            fontsize=14, fontfamily='monospace', color='#e2e8f0')

# Freccia 1
ax.annotate('', xy=(5.6, 4.5), xytext=(4.9, 4.5),
            arrowprops=dict(arrowstyle='->', lw=4, color='#4338ca'))
ax.text(5.25, 4.9, 'Export', ha='center', va='center', 
        fontsize=16, fontweight='bold', color='#4338ca')

# STEP 2: File ONNX
onnx_box = FancyBboxPatch((5.9, 3.2), 4.2, 2.6, 
                         boxstyle="round,pad=0.15", 
                         facecolor='#fef3c7', 
                         edgecolor='#f59e0b', 
                         linewidth=2)
ax.add_patch(onnx_box)

ax.text(8, 5.1, 'File ONNX', ha='center', va='center', 
        fontsize=20, fontweight='bold', color='#92400e')

# Icona file ANCORA PIU' GRANDE
file_icon = patches.Rectangle((7.1, 3.8), 1.8, 1.6, 
                             facecolor='#fed7aa', 
                             edgecolor='#ea580c', 
                             linewidth=2)
ax.add_patch(file_icon)

# Piega del file
fold = patches.Polygon([(8.7, 5.4), (8.9, 5.4), (8.9, 5.2)], 
                      facecolor='#ea580c')
ax.add_patch(fold)

# Testo
ax.text(8, 4.6, 'model.onnx', ha='center', va='center', 
        fontsize=15, fontweight='bold', color='#9a3412')
ax.text(8, 4.3, 'Grafi + Pesi', ha='center', va='center', 
        fontsize=13, color='#9a3412')
ax.text(8, 4.1, 'Metadati', ha='center', va='center', 
        fontsize=13, color='#9a3412')

# Freccia 2
ax.annotate('', xy=(11.0, 4.5), xytext=(10.3, 4.5),
            arrowprops=dict(arrowstyle='->', lw=4, color='#4338ca'))
ax.text(10.65, 4.9, 'Parse', ha='center', va='center', 
        fontsize=16, fontweight='bold', color='#4338ca')

# STEP 3: Grafo Computazionale
graph_box = FancyBboxPatch((11.3, 3.2), 4.2, 2.6, 
                          boxstyle="round,pad=0.15", 
                          facecolor='#e0e7ff', 
                          edgecolor='#6366f1', 
                          linewidth=2)
ax.add_patch(graph_box)

ax.text(13.4, 5.5, 'Grafo Computazionale', ha='center', va='center', 
        fontsize=20, fontweight='bold', color='#4338ca')

# Nodi SINISTRA - ANCORA PIU' DISTANZIATI
left_nodes = [
    (12.1, 5.1, 'Input [1,4]', '#dcfce7', '#16a34a'),
    (12.1, 4.5, 'Linear (4→8)', '#fef2f2', '#dc2626'),
    (12.1, 3.9, 'ReLU', '#fef3c7', '#f59e0b')
]

# Nodi DESTRA - ANCORA PIU' DISTANZIATI
right_nodes = [
    (14.7, 4.5, 'Linear (8→2)', '#f3e8ff', '#a855f7'),
    (14.7, 3.9, 'Output [1,2]', '#ecfdf5', '#10b981')
]

# Disegna tutti i nodi
all_nodes = left_nodes + right_nodes
for x, y, text, facecolor, edgecolor in all_nodes:
    node = FancyBboxPatch((x-0.5, y-0.1), 1, 0.2, 
                         boxstyle="round,pad=0.03", 
                         facecolor=facecolor, 
                         edgecolor=edgecolor)
    ax.add_patch(node)
    ax.text(x, y, text, ha='center', va='center', 
            fontsize=12, fontweight='bold', color='#374151')

# Linee CHE NON ENTRANO NEI RETTANGOLINI
ax.plot([12.1, 12.1], [5.0, 4.6], 'k-', lw=3, color='#6b7280')
ax.plot([12.1, 12.1], [4.4, 4.0], 'k-', lw=3, color='#6b7280')
ax.plot([12.6, 14.2], [4.5, 4.5], 'k-', lw=3, color='#6b7280')
ax.plot([14.7, 14.7], [4.4, 4.0], 'k-', lw=3, color='#6b7280')

# Caratteristiche
char_box = FancyBboxPatch((1.5, 0.3), 13, 1.5, 
                         boxstyle="round,pad=0.1", 
                         facecolor='#f8fafc', 
                         edgecolor='#cbd5e1',
                         linewidth=2)
ax.add_patch(char_box)

ax.text(8, 1.5, 'Caratteristiche dei Grafi ONNX', 
        ha='center', va='center', fontsize=22, fontweight='bold', color='#1e40af')

chars = [
    (2.5, 1.1, '#16a34a', 'Nodi: Contengono operazioni specifiche (Conv, ReLU, Linear...)'),
    (2.5, 0.9, '#dc2626', 'Archi: Definiscono il flusso di tensori tra operazioni'),
    (2.5, 0.7, '#7c3aed', 'Informazione: Concentrata nei nodi (tipi, dimensioni, parametri)')
]

for x, y, color, text in chars:
    circle = patches.Circle((x, y), 0.08, facecolor=color)
    ax.add_patch(circle)
    ax.text(x + 0.25, y, text, ha='left', va='center', fontsize=15, color='#374151')

plt.tight_layout()
plt.savefig('processo_onnx.png', dpi=300, bbox_inches='tight', 
           facecolor='white', edgecolor='none', pad_inches=0.2)
plt.savefig('processo_onnx.svg', bbox_inches='tight', 
           facecolor='white', edgecolor='none', pad_inches=0.2)
plt.show()

print("FATTO! Ora dovrebbe essere DRITTO!")