import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# 1. 임베딩 로드
merged_embeddings = np.load("./2d_plot/merged_all_embeddings.npy")  # base
bias_embeddings_A = np.load("./2d_plot/100/bias_all_embeddings_Attributes_Structure_Entropy.npy")      # bias
bias_embeddings_P = np.load("./2d_plot/100/bias_all_embeddings_PCA.npy")      # bias
bias_embeddings_R = np.load("./2d_plot/100/bias_all_embeddings_Reasoning.npy")      # bias
bias_embeddings_S = np.load("./2d_plot/100/bias_all_embeddings_Shakespeare.npy")      # bias

# 2. PCA 학습 및 변환
pca = PCA(n_components=2)
z_merged = pca.fit_transform(merged_embeddings)
z_bias_A = pca.transform(bias_embeddings_A)
z_bias_P = pca.transform(bias_embeddings_P)
z_bias_R = pca.transform(bias_embeddings_R)
z_bias_S = pca.transform(bias_embeddings_S)

# 3. Plot
plt.figure(figsize=(10, 8))
plt.scatter(z_merged[:, 0], z_merged[:, 1], alpha=0.3, s=10, label='Merged (Base)', color='gray')
plt.scatter(z_bias_A[:, 0], z_bias_A[:, 1], alpha=0.7, s=10, label='Bias Finetuned to Attributes_Structure_Entropy', color='red')
plt.scatter(z_bias_P[:, 0], z_bias_P[:, 1], alpha=0.7, s=10, label='Bias Finetuned to PCA', color='blue')
plt.scatter(z_bias_R[:, 0], z_bias_R[:, 1], alpha=0.7, s=10, label='Bias Finetuned to Reasoning', color='green')
plt.scatter(z_bias_S[:, 0], z_bias_S[:, 1], alpha=0.7, s=10, label='Shakespeare', color='yellow')
plt.legend()
plt.title("PCA Projection: Merged Base vs Bias Finetuned")
plt.xlabel("PCA Dimension 1")
plt.ylabel("PCA Dimension 2")
plt.tight_layout()
plt.savefig("pca_compare_merged_vs_bias_Total_window100.png", dpi=300)
plt.close()
