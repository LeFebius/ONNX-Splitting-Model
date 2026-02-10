import matplotlib.pyplot as plt
import numpy as np

# Dati dalla tesi
models = ['SimpleDNN', 'Custom Model', 'AlexNet', 'ResNet-18']
modularities = [0.0, 0.267, 0.474, 0.747]
total_nodes = [3, 12, 18, 71]

# Colori moderni
colors = ['#667eea', '#764ba2', '#f093fb', '#f5576c']

print("🎯 Generando scatter plot complessità vs modularità (versione corretta)...")

plt.figure(figsize=(10, 6))
plt.scatter(total_nodes, modularities, s=[100, 150, 200, 300], c=colors, alpha=0.7, 
           edgecolors='white', linewidth=2)

# Aggiunta etichette con posizionamento intelligente
for i, (nodes, mod, model) in enumerate(zip(total_nodes, modularities, models)):
    # Posizionamento personalizzato per ogni punto
    if model == 'ResNet-18':
        # ResNet-18: sposta l'etichetta a sinistra per non uscire dai bordi
        plt.annotate(model, (nodes, mod), xytext=(-80, 10), textcoords='offset points',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor=colors[i], alpha=0.3),
                    fontsize=10, fontweight='bold',
                    arrowprops=dict(arrowstyle='->', color='gray', alpha=0.6))
    elif model == 'SimpleDNN':
        # SimpleDNN: sposta in alto a destra
        plt.annotate(model, (nodes, mod), xytext=(15, 15), textcoords='offset points',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor=colors[i], alpha=0.3),
                    fontsize=10, fontweight='bold')
    elif model == 'Custom Model':
        # Custom Model: sposta leggermente a destra e sopra
        plt.annotate(model, (nodes, mod), xytext=(10, 15), textcoords='offset points',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor=colors[i], alpha=0.3),
                    fontsize=10, fontweight='bold')
    else:  # AlexNet
        # AlexNet: posizione standard
        plt.annotate(model, (nodes, mod), xytext=(10, 10), textcoords='offset points',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor=colors[i], alpha=0.3),
                    fontsize=10, fontweight='bold')

# RIMUOVO IL TITOLO - Non aggiungere plt.title()

plt.xlabel('Numero di Nodi', fontsize=12, fontweight='bold')
plt.ylabel('Modularità', fontsize=12, fontweight='bold')

# Aggiusto i limiti per dare più spazio alle etichette
plt.xlim(-2, 75)  # Spazio a sinistra per ResNet-18
plt.ylim(-0.05, 0.8)

plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('complessita_vs_modularita_pulito.png', dpi=300, bbox_inches='tight', 
            facecolor='white', edgecolor='none')
plt.close()

print("✅ Scatter plot corretto salvato come: complessita_vs_modularita_pulito.png")
print("🎨 Modifiche applicate:")
print("   ✓ Titolo rimosso")
print("   ✓ Etichetta ResNet-18 spostata a sinistra con freccia")
print("   ✓ Limiti assi aggiustati per contenere tutte le etichette")
print("   ✓ Posizionamento ottimizzato per ogni punto")

# VERSIONE ALTERNATIVA: Senza frecce ma con posizionamento ancora migliore
print("\n🔄 Generando versione alternativa senza frecce...")

plt.figure(figsize=(11, 7))  # Figura leggermente più larga
plt.scatter(total_nodes, modularities, s=[100, 150, 200, 300], c=colors, alpha=0.7, 
           edgecolors='white', linewidth=2)

# Posizionamento ottimizzato senza frecce
label_positions = {
    'SimpleDNN': (15, 15),
    'Custom Model': (10, 15), 
    'AlexNet': (10, 10),
    'ResNet-18': (-95, -5)  # Molto a sinistra e leggermente sotto
}

for i, (nodes, mod, model) in enumerate(zip(total_nodes, modularities, models)):
    offset_x, offset_y = label_positions[model]
    plt.annotate(model, (nodes, mod), xytext=(offset_x, offset_y), textcoords='offset points',
                bbox=dict(boxstyle='round,pad=0.4', facecolor=colors[i], alpha=0.3,
                         edgecolor=colors[i], linewidth=1),
                fontsize=11, fontweight='bold', ha='center')

plt.xlabel('Numero di Nodi', fontsize=12, fontweight='bold')
plt.ylabel('Modularità', fontsize=12, fontweight='bold')

# Limiti ottimizzati
plt.xlim(-5, 75)
plt.ylim(-0.05, 0.8)

plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('complessita_vs_modularita_alternative.png', dpi=300, bbox_inches='tight', 
            facecolor='white', edgecolor='none')
plt.close()

print("✅ Versione alternativa salvata come: complessita_vs_modularita_alternative.png")
print("\n🎯 Hai ora 2 versioni:")
print("   1. complessita_vs_modularita_pulito.png (con freccia per ResNet-18)")
print("   2. complessita_vs_modularita_alternative.png (senza frecce, layout ottimizzato)")
print("\n📖 Entrambe pronte per la tesi!")