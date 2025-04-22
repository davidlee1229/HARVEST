from sklearn.manifold import TSNE
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# === [1] 데이터 로드 ===
bias_embeddings_A = np.load("./last/500/bias_all_embeddings_Attributes_Structure_Entropy.npy")
bias_embeddings_P = np.load("./last/500/bias_all_embeddings_PCA.npy")
bias_embeddings_R = np.load("./last/500/bias_all_embeddings_Reasoning.npy")

# === [2] 각 embedding 사이즈 확인 ===
n_A = len(bias_embeddings_A)
n_R = len(bias_embeddings_R)
n_P = len(bias_embeddings_P)

# === [3] 전체 데이터 합치기 ===
all_embeddings = np.concatenate([bias_embeddings_A, bias_embeddings_R, bias_embeddings_P], axis=0)

# === [4] NaN 값 체크 (중요) ===
if np.isnan(all_embeddings).any():
    raise ValueError("Embedding에 NaN 값이 포함되어 있습니다!")

# === [5] t-SNE 수행 ===
tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000)
z_all = tsne.fit_transform(all_embeddings)

# === [6] 인덱스 계산 ===
idx_A_start = 0
idx_R_start = idx_A_start + n_A
idx_P_start = idx_R_start + n_R

# # === [7] 시각화 ===
# plt.figure(figsize=(8, 6))

# plt.scatter(z_all[idx_A_start:idx_R_start, 0], z_all[idx_A_start:idx_R_start, 1],
#             alpha=0.5, s=6, label='Attr_Struct_Entropy', color='crimson')

# plt.scatter(z_all[idx_R_start:idx_P_start, 0], z_all[idx_R_start:idx_P_start, 1],
#             alpha=0.5, s=6, label='Reasoning', color='seagreen')

# plt.scatter(z_all[idx_P_start:, 0], z_all[idx_P_start:, 1],
#             alpha=0.5, s=6, label='PCA', color='royalblue')

# plt.xlabel("t-SNE Dimension 1", fontsize=12)
# plt.ylabel("t-SNE Dimension 2", fontsize=12)
# plt.title("t-SNE Projection of Bias Embeddings", fontsize=14)
# plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.08), ncol=3, fontsize=10)
# plt.tight_layout()
# plt.savefig("./last/tsne_compare_bias_100.png", dpi=300, bbox_inches='tight')
# plt.close()

#################################################################################3
# # === [8] 라벨 생성 ===
# labels = np.array(
#     [0] * n_A +  # Attr_Struct_Entropy
#     [1] * n_R +  # Reasoning
#     [2] * n_P    # PCA
# )

# # === [9] 정규화 (스케일 차이 보정) ===
# scaler = StandardScaler()
# all_embeddings_scaled = scaler.fit_transform(all_embeddings)

# # === [10] Silhouette Score ===
# sil_score = silhouette_score(all_embeddings_scaled, labels)
# print(f"Original Silhouette Score (higher is better): {sil_score:.4f}")  # 높을수록 좋음 (최대 1)

# # === [11] Davies-Bouldin Index ===
# db_index = davies_bouldin_score(all_embeddings_scaled, labels)
# print(f"Davies-Bouldin Index (lower is better): {db_index:.4f}")  # 낮을수록 좋음


# # === [12] ===
# sil_score = silhouette_score(z_all, labels)
# db_score = davies_bouldin_score(z_all, labels)

# print("")
# print(f"t-SNE Silhouette Score (higher is better): {sil_score:.4f}")
# print(f"t-SNE Davies-Bouldin Index (lower is better): {db_score:.4f}")
###############################################################################

# === [8] 라벨 생성 ===
labels = np.array([0]*n_A + [1]*n_R + [2]*n_P)

# === [9] SVM 분류기 학습 (RBF 커널 사용) ===
clf = SVC(kernel='rbf', gamma=0.01)
clf.fit(z_all, labels)

# === [10] Meshgrid 생성 ===
x_min, x_max = z_all[:, 0].min() - 5, z_all[:, 0].max() + 5
y_min, y_max = z_all[:, 1].min() - 5, z_all[:, 1].max() + 5
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 500),
                     np.linspace(y_min, y_max, 500))
Z = clf.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

# === [11] 시각화 ===
plt.figure(figsize=(8, 6))
plt.contourf(xx, yy, Z, alpha=0.2, cmap='coolwarm')  # 경계 시각화

# 원래의 포인트들 그리기
plt.scatter(z_all[idx_A_start:idx_R_start, 0], z_all[idx_A_start:idx_R_start, 1],
            alpha=0.6, s=8, label='Attr_Struct_Entropy', color='crimson')
plt.scatter(z_all[idx_R_start:idx_P_start, 0], z_all[idx_R_start:idx_P_start, 1],
            alpha=0.6, s=8, label='Reasoning', color='seagreen')
plt.scatter(z_all[idx_P_start:, 0], z_all[idx_P_start:, 1],
            alpha=0.6, s=8, label='PCA', color='royalblue')

plt.xlabel("t-SNE Dimension 1", fontsize=12)
plt.ylabel("t-SNE Dimension 2", fontsize=12)
plt.title("t-SNE with Non-Linear Decision Boundaries", fontsize=14)
plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.08), ncol=3, fontsize=10)
plt.tight_layout()
plt.savefig("./last/tsne_compare_bias_svm_boundary_500.png", dpi=300, bbox_inches='tight')
plt.close()