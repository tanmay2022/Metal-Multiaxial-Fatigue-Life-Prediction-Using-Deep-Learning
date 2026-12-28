
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# Load dataset
df = pd.read_csv("data/data_all_strain-controlled.csv")

# Remove unnecessary column
df = df.drop(columns=['Unnamed: 5'], errors='ignore')

target = 'Nf(label)'

# Select numerical input features
feature_cols = df.select_dtypes(
    include=[np.number]
).columns.tolist()

feature_cols = [
    col for col in feature_cols
    if col != target
]

# Create output directory
os.makedirs("target_vs_features", exist_ok=True)

# Plot each feature against target
for feature in feature_cols:

    plt.figure(figsize=(7, 5))

    plt.scatter(
        df[feature],
        df[target],
        alpha=0.6,
        s=20,
        color='royalblue'
    )

    plt.xlabel(feature, fontsize=12)
    plt.ylabel('Target: Nf(label)', fontsize=12)

    plt.title(
        f'{target} vs {feature}',
        fontsize=14
    )

    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        f'target_vs_features/{feature}_vs_target.png',
        dpi=300
    )

    plt.show()
    plt.close()

print("All feature plots generated!")

