#!/usr/bin/env python3
"""
Plot Record F1 scores for In-Context Learning (ICL) with different values of k.
This visualizes the performance of the Gemma model on the development set
with varying numbers of few-shot examples.
"""

import matplotlib.pyplot as plt
import numpy as np

# Data: (k, F1 score)
k_values = [0, 1, 3]
f1_scores = [0.1159, 0.2615, 0.3966]

# Create the plot
plt.figure(figsize=(8, 6))
plt.plot(k_values, f1_scores, marker='o', linewidth=2, markersize=10, 
         color='#2E86AB', label='Record F1')

# Add value labels on each point
for k, f1 in zip(k_values, f1_scores):
    plt.text(k, f1 + 0.015, f'{f1:.4f}', ha='center', va='bottom', 
             fontsize=10, fontweight='bold')

# Customize the plot
plt.xlabel('Number of Examples ($k$)', fontsize=12, fontweight='bold')
plt.ylabel('Record F1 Score', fontsize=12, fontweight='bold')
plt.title('ICL Performance on Development Set\nwith Different Numbers of Examples', 
          fontsize=14, fontweight='bold', pad=20)

# Set x-axis to show only integer values
plt.xticks(k_values)

# Set y-axis range to better show the improvement
plt.ylim(0, 0.45)
plt.yticks(np.arange(0, 0.46, 0.05))

# Add grid for better readability
plt.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)

# Add legend
plt.legend(loc='lower right', fontsize=11)

# Tight layout to prevent label cutoff
plt.tight_layout()

# Save the figure
output_file = 'icl_f1_vs_k.pdf'
plt.savefig(output_file, dpi=300, bbox_inches='tight')
print(f"Plot saved as {output_file}")

# Also save as PNG for quick preview
output_file_png = 'icl_f1_vs_k.png'
plt.savefig(output_file_png, dpi=300, bbox_inches='tight')
print(f"Plot also saved as {output_file_png}")

# Display the plot (if running in an interactive environment)
# plt.show()
