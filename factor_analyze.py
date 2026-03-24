from sklearn.decomposition import PCA
from scipy.linalg import eigh
import numpy as np
from sklearn.preprocessing import StandardScaler

# Стандартизация
scaler = StandardScaler()
X_scaled = scaler.fit_transform(spectra)

# Корреляционная матрица
R = np.corrcoef(X_scaled.T)

# Собственные значения
eigenvals, eigenvecs = eigh(R)
eigenvals = eigenvals[::-1]
eigenvecs = eigenvecs[:, ::-1]

# Критерий Кайзера
n_factors_linear = np.sum(eigenvals > 1)
print(f"Собственные значения: {eigenvals[:10].round(3)}")
print(f"Число факторов по Кайзеру: {n_factors_linear}")

# Извлечение факторов
loadings_linear = eigenvecs[:, :n_factors_linear] * np.sqrt(eigenvals[:n_factors_linear])

# Факторные значения
R_inv = np.linalg.pinv(R)
scores_linear = X_scaled @ R_inv @ loadings_linear

print(f"Линейные факторные значения: {scores_linear.shape}")