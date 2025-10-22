#!/usr/bin/env python3
"""
Plot Record F1 scores for In-Context Learning (ICL) with different values of k.
Academic style version with minimal decorations for publication.
"""

import matplotlib.pyplot as plt
import numpy as np

# Set publication-quality style
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 13
plt.rcParams['xtick.labelsize'] = 11
plt.rcParams['ytick.labelsize'] = 11
plt.rcParams['legend.fontsize'] = 11

# Data: (k, F1 score)
k_values = [0, 1, 3]
f1_scores = [0.1159, 0.2615, 0.3966]

# Create the plot
fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(k_values, f1_scores, marker='o', linewidth=2.5, markersize=8, 
        color='#1f77b4', label='Gemma ICL')

# Add value labels on each point
for k, f1 in zip(k_values, f1_scores):
    ax.text(k, f1 + 0.012, f'{f1:.4f}', ha='center', va='bottom', 
            fontsize=10)

# Customize the plot
ax.set_xlabel('Number of Examples ($k$)', fontsize=12)
ax.set_ylabel('Record F1 Score', fontsize=12)
ax.set_title('ICL Performance on Development Set', fontsize=13)

# Set x-axis to show only integer values
ax.set_xticks(k_values)
ax.set_xticklabels(['0\n(zero-shot)', '1', '3'])

# Set y-axis range
ax.set_ylim(0, 0.45)
ax.set_yticks(np.arange(0, 0.46, 0.05))

# Add grid
ax.grid(True, alpha=0.2, linestyle='--', linewidth=0.8)

# Remove top and right spines for cleaner look
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# Add legend
ax.legend(loc='lower right', frameon=True, fancybox=False, shadow=False)

# Tight layout
plt.tight_layout()

# Save the figure
output_file = 'icl_f1_vs_k_academic.pdf'
plt.savefig(output_file, dpi=300, bbox_inches='tight')
print(f"Academic-style plot saved as {output_file}")

output_file_png = 'icl_f1_vs_k_academic.png'
plt.savefig(output_file_png, dpi=300, bbox_inches='tight')
print(f"Academic-style plot also saved as {output_file_png}")
