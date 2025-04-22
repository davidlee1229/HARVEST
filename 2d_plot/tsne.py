from sklearn.manifold import TSNE
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

merged_embeddings = np.load("./last/merged_all_embeddings.npy")  # base
bias_embeddings_A = np.load("./last/10/bias_all_embeddings_Attributes_Structure_Entropy.npy")
bias_embeddings_P = np.load("./last/10/bias_all_embeddings_PCA.npy")
bias_embeddings_R = np.load("./last/10/bias_all_embeddings_Reasoning.npy")
bias_embeddings_S = np.load("./last/bias_all_embeddings_Shakespeare.npy")

# 모든 데이터를 하나로 합치기 (concat 순서 중요)
all_embeddings = np.concatenate([
    merged_embeddings,
    bias_embeddings_S,
    bias_embeddings_A,
    bias_embeddings_R,
    bias_embeddings_P
], axis=0)

# t-SNE 실행
tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000)
z_all = tsne.fit_transform(all_embeddings)

# 나눠서 인덱스 계산
n_base = len(merged_embeddings)
n_S = len(bias_embeddings_S)
n_A = len(bias_embeddings_A)
n_R = len(bias_embeddings_R)
n_P = len(bias_embeddings_P)

idx_S = n_base
idx_A = idx_S + n_S
idx_R = idx_A + n_A
idx_P = idx_R + n_R

# 시각화
plt.figure(figsize=(12, 9))
plt.scatter(z_all[:n_base, 0], z_all[:n_base, 1], alpha=0.1, s=4, label='Merged (Base)', color='gray')
plt.scatter(z_all[idx_S:idx_A, 0], z_all[idx_S:idx_A, 1], alpha=0.4, s=4, label='Shakespeare', color='gold')
plt.scatter(z_all[idx_A:idx_R, 0], z_all[idx_A:idx_R, 1], alpha=0.4, s=4, label='Attr_Struc_Entropy', color='crimson')
plt.scatter(z_all[idx_R:idx_P, 0], z_all[idx_R:idx_P, 1], alpha=0.4, s=4, label='Reasoning', color='seagreen')
plt.scatter(z_all[idx_P:, 0], z_all[idx_P:, 1], alpha=0.4, s=4, label='PCA', color='royalblue')

plt.xlabel("t-SNE Dimension 1", fontsize=12)
plt.ylabel("t-SNE Dimension 2", fontsize=12)
plt.title("t-SNE Projection: Base vs Bias", fontsize=14)
plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.08), ncol=2, fontsize=10)
plt.tight_layout()
plt.savefig("./last/tsne_compare_merged_vs_bias_10.png", dpi=300, bbox_inches='tight')
plt.close()
