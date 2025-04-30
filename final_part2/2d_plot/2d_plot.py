import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# 1. 임베딩 로드
merged_embeddings = np.load("./2d_plot/merged_all_text.npy")
bias_embeddings_P = np.load("./2d_plot/100_bias_Attributes_Structure_Entropy.npy")
bias_embeddings_S = np.load("./2d_plot/shakespeare.npy")

# 2. PCA 학습 및 변환
pca = PCA(n_components=2)
z_merged = pca.fit_transform(merged_embeddings)
z_bias_P = pca.fit_transform(bias_embeddings_P)
# z_merged = pca.transform(merged_embeddings)
z_bias_S = pca.transform(bias_embeddings_S)

# 3. Plot
plt.figure(figsize=(8, 6))

plt.scatter(z_merged[:, 0], z_merged[:, 1], alpha=0.1, s=4, label='Merged (Base)', color='gray')
plt.scatter(z_bias_S[:, 0], z_bias_S[:, 1], alpha=0.4, s=4, label='Shakespeare', color='gold')
plt.scatter(z_bias_P[:, 0], z_bias_P[:, 1], alpha=0.4, s=4, label='100_bias_Attributes_Structure_Entropy.npy', color='royalblue')

plt.xlabel("PCA Dimension 1", fontsize=12)
plt.ylabel("PCA Dimension 2", fontsize=12)
plt.title("PCA Projection: Base vs Bias (PCA : Merged)", fontsize=14)

plt.legend(loc='upper center', bbox_to_anchor=(0.1, -0.08), ncol=2, fontsize=10)
plt.tight_layout()
plt.savefig("./2d_plot/pca_PCA.png", dpi=300, bbox_inches='tight')
plt.close()
