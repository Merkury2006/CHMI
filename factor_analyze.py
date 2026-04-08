import numpy as np
import pandas as pd
import matplotlib

matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from scipy.linalg import eigh, pinv

plt.ion()


class FactorLinearAnalyzer:
    def __init__(self):
        self.loadings = None
        self.scores = None
        self.eigenvals = None
        self.n_factors = None
        self._scaler = StandardScaler()

        self.fig = None
        self.ax = None

    def fit(self, X):
        self._scaler.fit(X)
        self._scaler.scale_ = np.std(X, axis=0, ddof=1)
        X_scaled = self._scaler.transform(X)

        R = np.corrcoef(X_scaled.T)

        eigenvals, eigenvecs = eigh(R)
        eigenvals = eigenvals[::-1]
        eigenvecs = eigenvecs[:, ::-1]

        n_factors = np.sum(eigenvals > 1)

        if n_factors < 2:
            n_factors = 2

        self.n_factors = n_factors
        self.eigenvals = eigenvals[:n_factors]
        self.loadings = eigenvecs[:, :n_factors] * np.sqrt(self.eigenvals)
        self.scores = X_scaled @ pinv(R) @ self.loadings

        self._update_plot()

        return self

    def varimax(self, normalize=True, max_iter=100, tol=1e-4):
        if self.loadings is None:
            raise ValueError("Модель не обучена. Сначала вызовите fit().")

        L = self.loadings.copy()
        n_vars, n_factors = L.shape

        if normalize:
            h2 = np.diag(L @ L.T)
            row_norms = np.sqrt(h2)
            L = L / row_norms[:, np.newaxis]

        T = np.eye(n_factors)
        L_rot = L @ T

        for iteration in range(max_iter):
            T_old = T.copy()

            for i in range(n_factors):
                for j in range(i + 1, n_factors):
                    x = L_rot[:, i]
                    y = L_rot[:, j]

                    p = len(x)
                    u = x ** 2 - y ** 2
                    v = 2 * x * y

                    sum_u = np.sum(u)
                    sum_v = np.sum(v)
                    sum_u2 = np.sum(u ** 2)
                    sum_v2 = np.sum(v ** 2)
                    sum_uv = np.sum(u * v)

                    numerator = 2 * (p * sum_uv - sum_u * sum_v)
                    denominator = p * (sum_u2 - sum_v2) - (sum_u ** 2 - sum_v ** 2)

                    if abs(denominator) < 1e-12:
                        theta = 0
                    else:
                        theta = 0.25 * np.arctan2(numerator, denominator)

                    rot = np.array([[np.cos(theta), -np.sin(theta)],
                                    [np.sin(theta), np.cos(theta)]])

                    T[:, [i, j]] = T[:, [i, j]] @ rot
                    L_rot[:, [i, j]] = L_rot[:, [i, j]] @ rot

            if np.max(np.abs(T - T_old)) < tol:
                break

        if normalize:
            self.loadings = (self.loadings.copy() / row_norms[:, np.newaxis]) @ T
            self.loadings = self.loadings * row_norms[:, np.newaxis]
        else:
            self.loadings = self.loadings @ T

        self._rotation_matrix = T

        if self.scores is not None:
            T_inv = pinv(T)
            self.scores = self.scores @ T_inv

        self._update_plot()

        return self

    def equamax(self, gamma=0.5, normalize=True, max_iter=100, tol=1e-6):
        if self.loadings is None:
            raise ValueError("Модель не обучена. Сначала вызовите fit().")

        L = self.loadings.copy()
        n_vars, n_factors = L.shape

        if gamma is None:
            gamma = n_factors / (2 * n_vars)

        if normalize:
            row_norms = np.sqrt(np.sum(L ** 2, axis=1))
            L_norm = L / row_norms[:, np.newaxis]
        else:
            L_norm = L

        T = np.eye(n_factors)

        for iteration in range(max_iter):
            T_old = T.copy()
            L_rot = L_norm @ T
            L_sq = L_rot ** 2

            alpha = 1 - gamma
            beta = gamma / n_factors

            for j in range(n_factors):
                for k in range(j + 1, n_factors):
                    u = L_sq[:, j] - L_sq[:, k]
                    v = 2 * L_rot[:, j] * L_rot[:, k]

                    w = alpha * (1 / n_vars) + beta
                    a = np.sum(u ** 2 - v ** 2) * w
                    b = 2 * np.sum(u * v) * w

                    if a == 0 and b == 0:
                        theta = 0
                    else:
                        theta = 0.25 * np.arctan2(b, a)

                    rot = np.array([[np.cos(theta), -np.sin(theta)],
                                    [np.sin(theta), np.cos(theta)]])

                    T[:, [j, k]] = T[:, [j, k]] @ rot
                    L_rot[:, [j, k]] = L_rot[:, [j, k]] @ rot
                    L_sq = L_rot ** 2

            if np.max(np.abs(T - T_old)) < tol:
                break

        if normalize:
            self.loadings = L @ T
        else:
            self.loadings = L @ T

        self._rotation_matrix = T

        if self.scores is not None:
            T_inv = pinv(T)
            self.scores = self.scores @ T_inv

        self._update_plot()

        return self

    def _update_plot(self):
        """Обновляет график в одном окне (2D или 3D)"""
        if self.loadings is None:
            return

        n_factors = self.n_factors
        n_vars = self.loadings.shape[0]
        labels = [f'Var{i + 1}' for i in range(n_vars)]

        if n_factors not in [2, 3]:
            print(f"График только для 2 или 3 факторов. Сейчас: {n_factors} факторов")
            return

        # Создаем окно при первом вызове
        if self.fig is None:
            self.fig = plt.figure(figsize=(8, 8))

        # Удаляем старые оси полностью
        if self.ax is not None:
            self.fig.delaxes(self.ax)

        # Создаем новые оси с нужной проекцией
        if n_factors == 3:
            from mpl_toolkits.mplot3d import Axes3D
            self.ax = self.fig.add_subplot(111, projection='3d')
        else:
            self.ax = self.fig.add_subplot(111)

        # Рисуем график
        if n_factors == 2:
            for i, row in enumerate(self.loadings):
                x, y = row[0], row[1]
                self.ax.scatter(x, y, s=100, color='steelblue', edgecolor='black')
                self.ax.annotate(labels[i], (x, y), xytext=(5, 5), textcoords='offset points')

            self.ax.axhline(0, color='gray', linestyle='--')
            self.ax.axvline(0, color='gray', linestyle='--')
            self.ax.set_xlim(-1.1, 1.1)
            self.ax.set_ylim(-1.1, 1.1)
            self.ax.set_xlabel('Factor 1')
            self.ax.set_ylabel('Factor 2')
            self.ax.set_title('Factor Loadings')
            self.ax.grid(True, alpha=0.3)

        else:  # n_factors == 3
            for i, row in enumerate(self.loadings):
                x, y, z = row[0], row[1], row[2]
                self.ax.scatter(x, y, z, s=100, color='steelblue', edgecolor='black')
                self.ax.text(x, y, z, labels[i], fontsize=9)

            self.ax.set_xlim(-1.1, 1.1)
            self.ax.set_ylim(-1.1, 1.1)
            self.ax.set_zlim(-1.1, 1.1)
            self.ax.set_xlabel('Factor 1')
            self.ax.set_ylabel('Factor 2')
            self.ax.set_zlabel('Factor 3')
            self.ax.set_title('Factor Loadings (3D)')
            self.ax.view_init(elev=20, azim=45)

        # Обновляем отображение
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        plt.pause(0.1)

    def plot(self):
        self._update_plot()


if __name__ == '__main__':
    np.random.seed(42)
    n_samples = 100

    fa = FactorLinearAnalyzer()

    F1 = np.random.randn(n_samples, 1)
    F2 = np.random.randn(n_samples, 1)

    X_2f = np.hstack([
        0.9 * F1 + 0.1 * np.random.randn(n_samples, 1),
        0.8 * F1 + 0.2 * np.random.randn(n_samples, 1),
        0.7 * F1 + 0.3 * np.random.randn(n_samples, 1),
        0.9 * F2 + 0.1 * np.random.randn(n_samples, 1),
        0.8 * F2 + 0.2 * np.random.randn(n_samples, 1),
        0.7 * F2 + 0.3 * np.random.randn(n_samples, 1),
    ])

    fa.fit(X_2f)
    fa.varimax()


    F3 = np.random.randn(n_samples, 1)

    X_3f = np.hstack([
        0.9 * F1 + 0.1 * np.random.randn(n_samples, 1),
        0.8 * F1 + 0.2 * np.random.randn(n_samples, 1),
        0.7 * F1 + 0.3 * np.random.randn(n_samples, 1),
        0.9 * F2 + 0.1 * np.random.randn(n_samples, 1),
        0.8 * F2 + 0.2 * np.random.randn(n_samples, 1),
        0.7 * F2 + 0.3 * np.random.randn(n_samples, 1),
        0.9 * F3 + 0.1 * np.random.randn(n_samples, 1),
        0.8 * F3 + 0.2 * np.random.randn(n_samples, 1),
        0.7 * F3 + 0.3 * np.random.randn(n_samples, 1),
    ])

    fa.fit(X_3f)
    fa.varimax()

    plt.ioff()
    plt.show()