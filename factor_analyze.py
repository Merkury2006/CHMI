import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from scipy.linalg import eigh, pinv


class FactorLinearAnalyzer:
    def __init__(self):
        self.loadings = None
        self.scores = None
        self.eigenvals = None
        self.n_factors = None
        self._scaler = StandardScaler()

    def fit(self, X):
        self._scaler.fit(X)
        self._scaler.scale_ = np.std(X, axis=0, ddof=1)
        X_scaled = self._scaler.transform(X)

        R = np.corrcoef(X_scaled.T)

        eigenvals, eigenvecs = eigh(R)
        eigenvals = eigenvals[::-1]
        eigenvecs = eigenvecs[:, ::-1]

        n_factors = np.sum(eigenvals > 1)

        self.n_factors = n_factors
        self.eigenvals = eigenvals[:n_factors]
        self.loadings = eigenvecs[:, :n_factors] * np.sqrt(self.eigenvals)
        self.scores = X_scaled @ pinv(R) @ self.loadings

        return self

    def plot(self):
        n_vars = self.loadings.shape[0]
        n_factors = self.n_factors
        labels = [f'Var{i + 1}' for i in range(n_vars)]

        # 2 фактора
        if n_factors == 2:
            plt.figure(figsize=(8, 8))
            for i, row in enumerate(self.loadings):
                x = row[0]
                y = row[1]
                plt.scatter(x, y, s=100, color='steelblue', edgecolor='black')
                plt.annotate(labels[i], (x, y), xytext=(5, 5), textcoords='offset points')
            plt.axhline(0, color='gray', linestyle='--')
            plt.axvline(0, color='gray', linestyle='--')
            plt.xlim(-1.1, 1.1)
            plt.ylim(-1.1, 1.1)
            plt.xlabel('Factor 1')
            plt.ylabel('Factor 2')
            plt.title('Factor Loadings')
            plt.grid(True, alpha=0.3)
            plt.show()

        # 3 фактора
        elif n_factors == 3:
            from mpl_toolkits.mplot3d import Axes3D
            fig = plt.figure(figsize=(10, 8))
            ax = fig.add_subplot(111, projection='3d')
            for i, row in enumerate(self.loadings):
                ax.scatter(row[0], row[1], row[2], s=100, color='steelblue', edgecolor='black')
                ax.text(row[0], row[1], row[2], labels[i], fontsize=9)
            ax.set_xlabel('Factor 1')
            ax.set_ylabel('Factor 2')
            ax.set_zlabel('Factor 3')
            ax.set_title('Factor Loadings (3D)')
            ax.view_init(elev=20, azim=45)
            plt.show()

        # Не поддерживается
        else:
            print(f"График не поддерживается для {n_factors} факторов. Нужно 2 или 3 фактора.")

if __name__ == '__main__':
    spectra_3x3 = [
        [6.6, 3.9, 4.7],  # испытуемый 1
        [7.0, 5.6, 1.3],  # испытуемый 2
        [5.4, 6.8, 5.1]  # испытуемый 3
    ]
    df = pd.DataFrame(spectra_3x3)
    df.to_csv('spectra_3x3.csv', index=False)

    spectra_6x5 = np.array([
        [95.1, 60.6, 45.5, 25.3, 11.2],
        [100.8, 60.8, 43.9, 24.1, 11.6],
        [88.2, 59.5, 44.1, 26.8, 11.3],
        [92.4, 61.2, 46.2, 27.5, 11.8],
        [85.7, 58.9, 42.8, 23.9, 10.9],
        [98.3, 62.1, 47.3, 28.2, 12.1]
    ])
    df = pd.DataFrame(spectra_6x5)
    df.to_csv('spectra_6x5.csv', index=False)

    spectra_3factors= np.array([
        # Фактор 1 (дельта, 1-3 Гц) — каналы 0-2
        [52.1, 55.2, 48.5, 18.2, 12.5, 8.5, 6.2, 4.5, 3.8, 3.2, 2.8, 2.5],
        [48.5, 51.2, 45.8, 16.5, 11.2, 7.8, 5.5, 4.2, 3.5, 3.0, 2.6, 2.3],
        [55.2, 58.5, 52.1, 19.5, 13.8, 9.2, 6.8, 4.9, 4.1, 3.5, 3.0, 2.7],

        # Фактор 2 (тета, 4-7 Гц) — каналы 3-5 (пик на 6 Гц)
        [8.5, 11.2, 18.5, 32.5, 42.1, 48.5, 35.2, 22.5, 15.2, 10.5, 7.8, 5.5],
        [7.8, 10.5, 17.2, 30.5, 39.5, 45.8, 33.5, 21.2, 14.5, 9.8, 7.2, 5.2],
        [9.2, 12.5, 19.8, 34.5, 44.2, 50.5, 37.2, 24.5, 16.5, 11.5, 8.5, 6.0],

        # Фактор 3 (альфа, 8-12 Гц) — каналы 6-8 (пик на 10 Гц)
        [5.2, 6.5, 8.5, 12.5, 18.5, 28.5, 45.2, 58.5, 52.5, 38.5, 25.5, 18.5],
        [4.8, 6.0, 7.8, 11.5, 17.2, 26.5, 42.5, 55.2, 49.5, 36.5, 24.2, 17.5],
        [5.5, 7.0, 9.2, 13.5, 19.8, 29.5, 47.2, 60.5, 54.5, 40.5, 27.2, 19.8]
    ])

    factorAnalyzer = FactorLinearAnalyzer()

    factorAnalyzer.fit(spectra_3factors)
    print(factorAnalyzer.loadings)
    factorAnalyzer.plot()

    factorAnalyzer.fit(spectra_3x3)
    print(factorAnalyzer.loadings)
    factorAnalyzer.plot()

    factorAnalyzer.fit(spectra_6x5)
    print(factorAnalyzer.loadings)
    factorAnalyzer.plot()