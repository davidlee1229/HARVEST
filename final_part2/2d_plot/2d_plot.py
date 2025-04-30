import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

print("#"*100)
print("plotting data to 2D..")

merged_embeddings = np.load("./2d_plot/merged_all_text.npy")
bias_embeddings_A = np.load("./2d_plot/100_bias_Attributes_Structure_Entropy.npy")
bias_embeddings_S = np.load("./2d_plot/shakespeare.npy")
bias_embeddings_P = np.load("./2d_plot/100_bias_PCA.npy")
bias_embeddings_R = np.load("./2d_plot/100_bias_Reasoning.npy")


pca = PCA(n_components=2)
z_merged = pca.fit_transform(merged_embeddings)
z_bias_P = pca.fit_transform(bias_embeddings_P)
z_bias_R = pca.fit_transform(bias_embeddings_R)
z_bias_A = pca.fit_transform(bias_embeddings_A)
z_bias_S = pca.transform(bias_embeddings_S)


plt.figure(figsize=(8, 6))

plt.scatter(z_merged[:, 0], z_merged[:, 1], alpha=0.1, s=4, label='Merged (Base)', color='gray')
plt.scatter(z_bias_S[:, 0], z_bias_S[:, 1], alpha=0.4, s=4, label='Shakespeare', color='gold')
plt.scatter(z_bias_A[:, 0], z_bias_A[:, 1], alpha=0.4, s=4, label='100_bias_Attributes_Structure_Entropy.npy', color='crimson')
plt.scatter(z_bias_P[:, 0], z_bias_P[:, 1], alpha=0.4, s=4, label='100_bias_PCA.npy', color='royalblue')
plt.scatter(z_bias_R[:, 0], z_bias_R[:, 1], alpha=0.4, s=4, label='100_bias_Reasoning.npy', color='seagreen')

plt.xlabel("PCA Dimension 1", fontsize=12)
plt.ylabel("PCA Dimension 2", fontsize=12)
plt.title("PCA Projection: with Merged PCs", fontsize=14)

plt.legend(loc='upper center', bbox_to_anchor=(0.1, -0.08), ncol=2, fontsize=10)
plt.tight_layout()
plt.savefig("./2d_plot/pca.png", dpi=300, bbox_inches='tight')
plt.close()

print("Done!")