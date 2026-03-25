from sklearn.decomposition import PCA
from scipy.linalg import eigh
import numpy as np
from sklearn.preprocessing import StandardScaler

def factor_lineal_analyze(X : np.ndarray):
    # Стандартизация
    sc = StandardScaler()

    sc.fit(X)
    sc.scale_ = np.std(X, axis=0, ddof=1)
    X_scaled = sc.transform(X)

    # Корреляционная матрица
    R = np.corrcoef(X_scaled.T)

    eigenvals, eigenvecs = eigh(R)
    eigenvals = eigenvals[::-1]
    eigenvecs = eigenvecs[:, ::-1]


    # Критерий Кайзера
    n_factors_linear = np.sum(eigenvals > 1)

    # Извлечение факторов
    loadings_linear = eigenvecs[:, :n_factors_linear] * np.sqrt(eigenvals[:n_factors_linear])

    # Факторные значения
    R_inv = np.linalg.pinv(R)
    scores_linear = X_scaled @ R_inv @ loadings_linear

    return scores_linear