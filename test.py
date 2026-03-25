import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from scipy.linalg import eigh

n_subjects = 3 # количество испытуемых
n_freqs = 3 # количество частот (1-30 Гц)
freqs = np.arange(1, n_freqs + 1)



true_alpha = np.random.randn(n_subjects) * 1.5 + 0.5
true_theta = np.random.randn(n_subjects) * 1.2
true_delta = np.random.randn(n_subjects) * 1.0

spectra = np.array([
    [6.6, 3.9, 4.7],
    [7.0, 5.6, 1.3],
    [5.4, 6.8, 5.1]
])

# for i in range(n_subjects):
#     alpha_profile = np.exp(-(freqs - 10) ** 2 / (2 * 2 ** 2))
#     theta_profile = np.exp(-(freqs - 6) ** 2 / (2 * 1.5 ** 2))
#     delta_profile = np.exp(-(freqs - 2) ** 2 / (2 * 1 ** 2))
#
#     spectra[i] += true_alpha[i] * alpha_profile * 2
#     spectra[i] += true_theta[i] * theta_profile * 1.5
#     spectra[i] += true_delta[i] * delta_profile
#     spectra[i] += np.random.randn(n_freqs) * 0.05


sc = StandardScaler()

sc.fit(spectra)
sc.scale_ = np.std(spectra, axis=0, ddof=1)
X_scaled = sc.transform(spectra)

R = np.corrcoef(X_scaled.T)
eigenvals, eigenvecs = eigh(R)
eigenvals = eigenvals[::-1]
eigenvecs = eigenvecs[:, ::-1]

n_factors = np.sum(eigenvals > 1)
print(f"Число факторов: {n_factors}")
print(f"Собственные значения: {eigenvals.round(3)}")
print(f"Объясненная дисперсия: {np.sum(eigenvals[:n_factors]) / np.sum(eigenvals) * 100:.1f}%")

# Извлечение факторов
loadings = eigenvecs[:, :n_factors] * np.sqrt(eigenvals[:n_factors])

# Факторные значения
R_inv = np.linalg.pinv(R)
scores = X_scaled @ R_inv @ loadings


plt.figure(figsize=(12, 3))
for i in range(n_factors):
    plt.subplot(1, n_factors, i + 1)
    plt.bar(freqs, loadings[:, i], width=0.8, color='steelblue')
    plt.xlabel('Частота (Гц)')
    plt.ylabel('Нагрузка')
    plt.title(f'Фактор {i + 1}')
    plt.axhline(y=0, color='k', linewidth=0.5)
    plt.axvspan(1, 4, alpha=0.1, color='gray')
    plt.axvspan(4, 8, alpha=0.1, color='blue')
    plt.axvspan(8, 13, alpha=0.1, color='green')
    plt.axvspan(13, 30, alpha=0.1, color='orange')
    plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


X_reconstructed = scores @ loadings.T
reconstruction_error = np.mean((X_scaled - X_reconstructed) ** 2)

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(freqs, X_scaled[0], 'b-', label='Исходный', linewidth=2)
plt.plot(freqs, X_reconstructed[0], 'r--', label='Восстановленный', linewidth=2)
plt.xlabel('Частота (Гц)')
plt.ylabel('Стандартизованная мощность')
plt.title(f'Восстановление спектра (MSE={reconstruction_error:.4f})')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.scatter(X_scaled[0], X_reconstructed[0], alpha=0.7)
plt.plot([-3, 3], [-3, 3], 'k--')
plt.xlabel('Исходное')
plt.ylabel('Восстановленное')
plt.title('Исходное vs восстановленное')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()