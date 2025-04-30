from sklearn.manifold import TSNE
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

print("#"*100)
print("\t[sys] Plot t-SNE...")

bias_embeddings_A = np.load("./2d_plot/100_bias_Attributes_Structure_Entropy.npy")
bias_embeddings_P = np.load("./2d_plot/100_bias_PCA.npy")
bias_embeddings_R = np.load("./2d_plot/100_bias_Reasoning.npy")
bias_embeddings_S = np.load("./2d_plot/shakespeare.npy")

all_embeddings = np.concatenate([
    bias_embeddings_S,
    bias_embeddings_A,
    bias_embeddings_R,
    bias_embeddings_P
], axis=0)

# t-SNE
tsne = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=1000)
z_all = tsne.fit_transform(all_embeddings)

n_S = len(bias_embeddings_S)
n_A = len(bias_embeddings_A)
n_R = len(bias_embeddings_R)
n_P = len(bias_embeddings_P)

idx_S = 0
idx_A = idx_S + n_S
idx_R = idx_A + n_A
idx_P = idx_R + n_R

plt.figure(figsize=(12, 9))
plt.scatter(z_all[idx_S:idx_A, 0], z_all[idx_S:idx_A, 1], alpha=0.4, s=4, label='Shakespeare', color='gold')
plt.scatter(z_all[idx_A:idx_R, 0], z_all[idx_A:idx_R, 1], alpha=0.4, s=4, label='Attr_Struc_Entropy', color='crimson')
plt.scatter(z_all[idx_R:idx_P, 0], z_all[idx_R:idx_P, 1], alpha=0.4, s=4, label='Reasoning', color='seagreen')
plt.scatter(z_all[idx_P:, 0], z_all[idx_P:, 1], alpha=0.4, s=4, label='PCA', color='royalblue')

plt.xlabel("t-SNE Dimension 1", fontsize=12)
plt.ylabel("t-SNE Dimension 2", fontsize=12)
plt.title("t-SNE Projection: Base vs Bias", fontsize=14)
plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.08), ncol=2, fontsize=10)
plt.tight_layout()
plt.savefig("./2d_plot/tsne.png", dpi=300, bbox_inches='tight')
print("\t[sys] Saved to ./2d_plot/tsne.png !")
plt.close()


# Scoring
labels = np.array(
    [0] * n_S +  
    [1] * n_A +  # Attr_Struct_Entropy
    [2] * n_R +  # Reasoning
    [3] * n_P    # PCA
)


scaler = StandardScaler()
all_embeddings_scaled = scaler.fit_transform(all_embeddings)


sil_score = silhouette_score(all_embeddings_scaled, labels)
print("#"*100)
print("\t[sys] Scoring Clusters...")
print(f"Original Silhouette Score (higher is better): {sil_score:.4f}")  # 높을수록 좋음 (최대 1)

db_index = davies_bouldin_score(all_embeddings_scaled, labels)
print(f"Davies-Bouldin Index (lower is better): {db_index:.4f}")  # 낮을수록 좋음


sil_score = silhouette_score(z_all, labels)
db_score = davies_bouldin_score(z_all, labels)

print("")
print(f"t-SNE Silhouette Score (higher is better): {sil_score:.4f}")
print(f"t-SNE Davies-Bouldin Index (lower is better): {db_score:.4f}")



# SVM
print("#"*100)
print("\t[sys] Applying Support Vector Machine...")
labels = np.array([0]*n_S + [1]*n_A + [2]*n_R + [3]*n_P )


clf = SVC(kernel='rbf', gamma=0.01)
clf.fit(z_all, labels)

x_min, x_max = z_all[:, 0].min() - 5, z_all[:, 0].max() + 5
y_min, y_max = z_all[:, 1].min() - 5, z_all[:, 1].max() + 5
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 500),
                     np.linspace(y_min, y_max, 500))
Z = clf.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

plt.figure(figsize=(8, 6))
plt.contourf(xx, yy, Z, alpha=0.2, cmap='coolwarm')

plt.scatter(z_all[idx_S:idx_A, 0], z_all[idx_S:idx_A, 1],alpha=0.6, s=8, label='Shakespeare', color='gold')
plt.scatter(z_all[idx_A:idx_R, 0], z_all[idx_A:idx_R, 1],alpha=0.6, s=8, label='Attr_Struct_Entropy', color='crimson')
plt.scatter(z_all[idx_R:idx_P, 0], z_all[idx_R:idx_P, 1],alpha=0.6, s=8, label='Reasoning', color='seagreen')
plt.scatter(z_all[idx_P:, 0], z_all[idx_P:, 1], alpha=0.6, s=8, label='PCA', color='royalblue')

plt.xlabel("t-SNE Dimension 1", fontsize=12)
plt.ylabel("t-SNE Dimension 2", fontsize=12)
plt.title("t-SNE with Non-Linear Decision Boundaries", fontsize=14)
plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.08), ncol=3, fontsize=10)
plt.tight_layout()
plt.savefig("./2d_plot/svm.png", dpi=300, bbox_inches='tight')
plt.close()
print("\t[sys] Saved to ./2d_plot/svm.png !")