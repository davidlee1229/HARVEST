import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# 1. 임베딩 로드
merged_embeddings = np.load("./2d_plot/last/merged_all_embeddings.npy")  # base
bias_embeddings_A = np.load("./2d_plot/last/500/bias_all_embeddings_Attributes_Structure_Entropy.npy")
bias_embeddings_P = np.load("./2d_plot/last/500/bias_all_embeddings_PCA.npy")
bias_embeddings_R = np.load("./2d_plot/last/500/bias_all_embeddings_Reasoning.npy")
bias_embeddings_S = np.load("./2d_plot/last/bias_all_embeddings_Shakespeare.npy")

# 2. PCA 학습 및 변환
pca = PCA(n_components=2)
z_bias_P = pca.fit_transform(bias_embeddings_P)
z_bias_S = pca.transform(bias_embeddings_S)
z_merged = pca.transform(merged_embeddings)
z_bias_A = pca.transform(bias_embeddings_A)
z_bias_R = pca.transform(bias_embeddings_R)

# 3. Plot
plt.figure(figsize=(8, 6))

plt.scatter(z_merged[:, 0], z_merged[:, 1], alpha=0.1, s=4, label='Merged (Base)', color='gray')
plt.scatter(z_bias_S[:, 0], z_bias_S[:, 1], alpha=0.4, s=4, label='Shakespeare', color='gold')
plt.scatter(z_bias_A[:, 0], z_bias_A[:, 1], alpha=0.4, s=4, label='Attr_Struc_Entropy', color='crimson')
plt.scatter(z_bias_R[:, 0], z_bias_R[:, 1], alpha=0.4, s=4, label='Reasoning', color='seagreen')
plt.scatter(z_bias_P[:, 0], z_bias_P[:, 1], alpha=0.4, s=4, label='PCA', color='royalblue')



# plt.xlim(1.0, 2.5)  # dim1 범위 고정
plt.xlabel("PCA Dimension 1", fontsize=12)
plt.ylabel("PCA Dimension 2", fontsize=12)
plt.title("PCA Projection: Base vs Bias (PCA : Shakespeare)", fontsize=14)

# 범례 박스 바깥으로
plt.legend(loc='upper center', bbox_to_anchor=(0.1, -0.08), ncol=2, fontsize=10)
plt.tight_layout()
plt.savefig("./2d_plot/last/pca_PCA.png", dpi=300, bbox_inches='tight')
plt.close()
