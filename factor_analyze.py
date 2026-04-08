import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from scipy.linalg import eigh, pinv

from factor_analysis import NonLinearFactorAnalyzer

# Включаем интерактивный режим для рантайм обновления
plt.ion()

class FactorLinearAnalyzer:
    def __init__(self):
        self.loadings = None
        self.scores = None
        self.eigenvals = None
        self.n_factors = None
        self._scaler = StandardScaler()

        self.fig = None
        self.axes = None
        self.current_plot_type = None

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

        # Автоматически строим график
        self._auto_plot()

        return self

    def varimax(self, normalize=True, max_iter=100, tol=1e-4):
        if self.loadings is None:
            raise ValueError("Модель не обучена. Сначала вызовите fit().")

        L = self.loadings.copy()
        n_vars, n_factors = L.shape

        # Kaiser нормализация
        if normalize:
            h2 = np.diag(L @ L.T)
            row_norms = np.sqrt(h2)
            L = L / row_norms[:, np.newaxis]

        # Инициализация
        T = np.eye(n_factors)
        L_rot = L @ T

        for iteration in range(max_iter):
            T_old = T.copy()

            # Попарное вращение всех комбинаций факторов
            for i in range(n_factors):
                for j in range(i + 1, n_factors):
                    # Вычисляем угол вращения по формуле Kaiser (1958)
                    x = L_rot[:, i]
                    y = L_rot[:, j]

                    # Вычисляем компоненты для формулы varimax
                    p = len(x)

                    # Нормированные квадраты
                    u = x ** 2 - y ** 2
                    v = 2 * x * y

                    # Суммы
                    sum_u = np.sum(u)
                    sum_v = np.sum(v)
                    sum_u2 = np.sum(u ** 2)
                    sum_v2 = np.sum(v ** 2)
                    sum_uv = np.sum(u * v)

                    # Вычисляем угол (правильная формула varimax)
                    numerator = 2 * (p * sum_uv - sum_u * sum_v)
                    denominator = p * (sum_u2 - sum_v2) - (sum_u ** 2 - sum_v ** 2)

                    if abs(denominator) < 1e-12:
                        theta = 0
                    else:
                        theta = 0.25 * np.arctan2(numerator, denominator)

                    # Матрица вращения для пары
                    rot = np.array([[np.cos(theta), -np.sin(theta)],
                                    [np.sin(theta), np.cos(theta)]])

                    # Обновляем глобальную матрицу вращения
                    T[:, [i, j]] = T[:, [i, j]] @ rot

                    # Обновляем повернутые нагрузки
                    L_rot[:, [i, j]] = L_rot[:, [i, j]] @ rot

            # Проверка сходимости
            if np.max(np.abs(T - T_old)) < tol:
                break

        # Применяем вращение к исходным нагрузкам
        if normalize:
            # Восстанавливаем масштаб после вращения
            self.loadings = (self.loadings.copy() / row_norms[:, np.newaxis]) @ T
            self.loadings = self.loadings * row_norms[:, np.newaxis]
        else:
            self.loadings = self.loadings @ T

        # Сохраняем матрицу вращения
        self._rotation_matrix = T

        # Обновляем факторные scores
        if self.scores is not None:
            T_inv = pinv(T)
            self.scores = self.scores @ T_inv

        self._auto_plot()


        return self

    def equamax(self, gamma=0.5, normalize=True, max_iter=100, tol=1e-6):
        if self.loadings is None:
            raise ValueError("Модель не обучена. Сначала вызовите fit().")

        L = self.loadings.copy()
        n_vars, n_factors = L.shape

        # Рекомендуемое значение gamma, если не указано иное
        if gamma is None:
            gamma = n_factors / (2 * n_vars)

        # Kaiser нормализация
        if normalize:
            row_norms = np.sqrt(np.sum(L ** 2, axis=1))
            L_norm = L / row_norms[:, np.newaxis]
        else:
            L_norm = L

        # Инициализация
        T = np.eye(n_factors)

        for iteration in range(max_iter):
            T_old = T.copy()

            L_rot = L_norm @ T
            L_sq = L_rot ** 2

            # Параметры для equimax
            alpha = 1 - gamma
            beta = gamma / n_factors

            for j in range(n_factors):
                for k in range(j + 1, n_factors):
                    # Вычисляем градиент для пары факторов
                    u = L_sq[:, j] - L_sq[:, k]
                    v = 2 * L_rot[:, j] * L_rot[:, k]

                    # Взвешенная сумма с учетом equimax критерия
                    w = alpha * (1 / n_vars) + beta

                    a = np.sum(u ** 2 - v ** 2) * w
                    b = 2 * np.sum(u * v) * w

                    if a == 0 and b == 0:
                        theta = 0
                    else:
                        theta = 0.25 * np.arctan2(b, a)

                    # Матрица вращения
                    rot = np.array([[np.cos(theta), -np.sin(theta)],
                                    [np.sin(theta), np.cos(theta)]])

                    T[:, [j, k]] = T[:, [j, k]] @ rot
                    L_rot[:, [j, k]] = L_rot[:, [j, k]] @ rot
                    L_sq = L_rot ** 2

            if np.max(np.abs(T - T_old)) < tol:
                break

        # Применяем вращение
        if normalize:
            self.loadings = L @ T
        else:
            self.loadings = L @ T

        self._rotation_matrix = T

        # Обновляем scores
        if self.scores is not None:
            T_inv = pinv(T)
            self.scores = self.scores @ T_inv

        self._auto_plot()

        return self

    def _auto_plot(self):
        """Автоматический выбор типа графика в зависимости от числа факторов"""
        if self.loadings is None:
            return

        n_factors = self.n_factors
        n_vars = self.loadings.shape[0]
        labels = [f'Var{i + 1}' for i in range(n_vars)]

        # Определяем тип графика
        if n_factors == 1:
            plot_type = '1d'
        elif n_factors == 2:
            plot_type = '2d'
        elif n_factors == 3:
            plot_type = '3d'
        else:
            plot_type = 'heatmap'

        # Создаем или обновляем график
        if self.fig is None or self.current_plot_type != plot_type:
            # Закрываем старый график если он есть
            if self.fig is not None:
                plt.close(self.fig)
            # Создаем новый
            self._create_figure(plot_type, labels)
        else:
            # Обновляем существующий
            self._update_figure(plot_type, labels)

        self.current_plot_type = plot_type

    def _create_figure(self, plot_type, labels):
        """Создание нового окна с графиком"""
        if plot_type == '1d':
            self.fig, self.ax = plt.subplots(figsize=(12, 6))
            self._plot_1d(labels, self.ax)
        elif plot_type == '2d':
            self.fig, self.ax = plt.subplots(figsize=(10, 8))
            self._plot_2d(labels, self.ax)
        elif plot_type == '3d':
            self.fig = plt.figure(figsize=(12, 10))
            self.ax = self.fig.add_subplot(111, projection='3d')
            self._plot_3d(labels, self.ax)
        elif plot_type == 'heatmap':
            # Для тепловой карты создаем 1x2 subplot
            self.fig, self.axes = plt.subplots(1, 2, figsize=(16, 8))
            self._plot_heatmap(labels, self.axes)

        plt.tight_layout()
        self.fig.canvas.draw()
        plt.pause(0.1)

    def _update_figure(self, plot_type, labels):
        """Обновление существующего графика"""
        if plot_type == '1d':
            self.ax.clear()
            self._plot_1d(labels, self.ax)
        elif plot_type == '2d':
            self.ax.clear()
            self._plot_2d(labels, self.ax)
        elif plot_type == '3d':
            self.ax.clear()
            self._plot_3d(labels, self.ax)
        elif plot_type == 'heatmap':
            for ax in self.axes:
                ax.clear()
            self._plot_heatmap(labels, self.axes)

        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        plt.pause(0.1)

    def _plot_1d(self, labels, ax):
        """График для 1 фактора (столбчатая диаграмма)"""
        loadings_1d = self.loadings.flatten()

        x_pos = np.arange(len(labels))
        bars = ax.bar(x_pos, loadings_1d, color='steelblue', edgecolor='black', alpha=0.7)

        # Цветовая кодировка по знаку
        for i, bar in enumerate(bars):
            if loadings_1d[i] < 0:
                bar.set_color('lightcoral')

        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
        ax.axhline(y=0.5, color='red', linestyle='--', alpha=0.5, label='High threshold')
        ax.axhline(y=-0.5, color='red', linestyle='--', alpha=0.5)

        ax.set_xlabel('Variables', fontsize=12)
        ax.set_ylabel('Factor Loadings', fontsize=12)
        ax.set_title(f'Factor Loadings (1 Factor, EV={self.eigenvals[0]:.3f})', fontsize=14)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(labels, rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Добавляем значения на столбцы
        for i, (bar, val) in enumerate(zip(bars, loadings_1d)):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + (0.05 if val >= 0 else -0.1),
                    f'{val:.2f}', ha='center', va='bottom' if val >= 0 else 'top', fontsize=8)

    def _plot_2d(self, labels, ax):
        """График для 2 факторов"""
        for i, row in enumerate(self.loadings):
            x, y = row[0], row[1]
            ax.scatter(x, y, s=150, color='steelblue', edgecolor='black', alpha=0.7, zorder=3)

            # Линия от центра
            ax.plot([0, x], [0, y], 'gray', alpha=0.3, linewidth=1, zorder=1)

            # Аннотация
            ax.annotate(labels[i], (x, y), xytext=(8, 8), textcoords='offset points',
                        fontsize=10, fontweight='bold',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7))

        # Окружность единичного радиуса
        circle = plt.Circle((0, 0), 1, fill=False, color='red', linestyle='--', alpha=0.3)
        ax.add_artist(circle)

        # Оси
        ax.axhline(0, color='black', linestyle='-', linewidth=0.8, alpha=0.5)
        ax.axvline(0, color='black', linestyle='-', linewidth=0.8, alpha=0.5)

        ax.set_xlim(-1.1, 1.1)
        ax.set_ylim(-1.1, 1.1)
        ax.set_xlabel(f'Factor 1 (EV={self.eigenvals[0]:.3f})', fontsize=12)
        ax.set_ylabel(f'Factor 2 (EV={self.eigenvals[1]:.3f})', fontsize=12)

        total_var = self.eigenvals.sum() / len(self.eigenvals) * 100 if hasattr(self, 'eigenvals') else 0
        ax.set_title(f'Factor Loadings (2 Factors, Total Variance: {total_var:.1f}%)', fontsize=14)
        ax.grid(True, alpha=0.3)

    def _plot_3d(self, labels, ax):
        """График для 3 факторов"""
        for i, row in enumerate(self.loadings):
            x, y, z = row[0], row[1], row[2]
            ax.scatter(x, y, z, s=100, color='steelblue', edgecolor='black', alpha=0.7)

            # Линия от центра
            ax.plot([0, x], [0, y], [0, z], 'gray', alpha=0.3, linewidth=1)

            # Аннотация
            ax.text(x, y, z, f'  {labels[i]}', fontsize=9, alpha=0.8)

        ax.set_xlim(-1.1, 1.1)
        ax.set_ylim(-1.1, 1.1)
        ax.set_zlim(-1.1, 1.1)

        ax.set_xlabel(f'Factor 1 (EV={self.eigenvals[0]:.3f})', fontsize=10)
        ax.set_ylabel(f'Factor 2 (EV={self.eigenvals[1]:.3f})', fontsize=10)
        ax.set_zlabel(f'Factor 3 (EV={self.eigenvals[2]:.3f})', fontsize=10)

        total_var = self.eigenvals.sum() / len(self.eigenvals) * 100
        ax.set_title(f'3D Factor Loadings (Total Variance: {total_var:.1f}%)', fontsize=14, pad=20)
        ax.view_init(elev=20, azim=45)

    def _plot_heatmap(self, labels, axes):
        """Тепловая карта для 4+ факторов"""
        # Левая часть: тепловая карта нагрузок
        im = axes[0].imshow(self.loadings, cmap='RdBu_r', aspect='auto', vmin=-1, vmax=1)

        # Настройка осей
        axes[0].set_xticks(range(self.n_factors))
        axes[0].set_xticklabels([f'F{i + 1}' for i in range(self.n_factors)], rotation=45, ha='right')
        axes[0].set_yticks(range(len(labels)))
        axes[0].set_yticklabels(labels)
        axes[0].set_xlabel('Factors', fontsize=12)
        axes[0].set_ylabel('Variables', fontsize=12)
        axes[0].set_title('Factor Loadings Matrix', fontsize=14)

        # Добавляем значения в ячейки
        for i in range(len(labels)):
            for j in range(self.n_factors):
                val = self.loadings[i, j]
                text_color = 'white' if abs(val) > 0.5 else 'black'
                axes[0].text(j, i, f'{val:.2f}', ha="center", va="center",
                             color=text_color, fontsize=8, fontweight='bold')

        # Colorbar
        plt.colorbar(im, ax=axes[0], label='Loading Strength', fraction=0.046, pad=0.04)

        # Правая часть: Scree plot
        axes[1].bar(range(1, self.n_factors + 1), self.eigenvals,
                    color='steelblue', edgecolor='black', alpha=0.7)
        axes[1].axhline(y=1, color='red', linestyle='--', linewidth=2, label='Kaiser criterion (λ=1)')
        axes[1].set_xlabel('Factor Number', fontsize=12)
        axes[1].set_ylabel('Eigenvalue', fontsize=12)
        axes[1].set_title('Scree Plot', fontsize=14)
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        # Добавляем значения на столбцы
        for i, val in enumerate(self.eigenvals):
            axes[1].text(i + 1, val + 0.05, f'{val:.2f}', ha='center', fontsize=9)

        # Добавляем информационную панель в правый верхний угол
        total_var = self.eigenvals.sum() / len(self.eigenvals) * 100
        info_text = f'Total Variance: {total_var:.1f}%\nFactors > 1: {np.sum(self.eigenvals > 1)}'
        axes[1].text(0.95, 0.95, info_text, transform=axes[1].transAxes,
                     fontsize=10, verticalalignment='top', horizontalalignment='right',
                     bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    def plot(self):
        """Публичный метод для ручного вызова графика"""
        self._auto_plot()


    # def plot(self):
    #     n_vars = self.loadings.shape[0]
    #     n_factors = self.n_factors
    #     labels = [f'Var{i + 1}' for i in range(n_vars)]
    #
    #     # 2 фактора
    #     if n_factors == 2:
    #         plt.figure(figsize=(8, 8))
    #         for i, row in enumerate(self.loadings):
    #             x = row[0]
    #             y = row[1]
    #             plt.scatter(x, y, s=100, color='steelblue', edgecolor='black')
    #             plt.annotate(labels[i], (x, y), xytext=(5, 5), textcoords='offset points')
    #         plt.axhline(0, color='gray', linestyle='--')
    #         plt.axvline(0, color='gray', linestyle='--')
    #         plt.xlim(-1.1, 1.1)
    #         plt.ylim(-1.1, 1.1)
    #         plt.xlabel('Factor 1')
    #         plt.ylabel('Factor 2')
    #         plt.title('Factor Loadings')
    #         plt.grid(True, alpha=0.3)
    #         plt.show()
    #
    #     # 3 фактора
    #     elif n_factors == 3:
    #         from mpl_toolkits.mplot3d import Axes3D
    #         fig = plt.figure(figsize=(10, 8))
    #         ax = fig.add_subplot(111, projection='3d')
    #         for i, row in enumerate(self.loadings):
    #             ax.scatter(row[0], row[1], row[2], s=100, color='steelblue', edgecolor='black')
    #             ax.text(row[0], row[1], row[2], labels[i], fontsize=9)
    #         ax.set_xlabel('Factor 1')
    #         ax.set_ylabel('Factor 2')
    #         ax.set_zlabel('Factor 3')
    #         ax.set_title('Factor Loadings (3D)')
    #         ax.view_init(elev=20, azim=45)
    #         plt.show()
    #
    #     # Не поддерживается
    #     else:
    #         print(f"График не поддерживается для {n_factors} факторов. Нужно 2 или 3 фактора.")

# if __name__ == '__main__':
#     spectra_3x3 = [
#         [6.6, 3.9, 4.7],  # испытуемый 1
#         [7.0, 5.6, 1.3],  # испытуемый 2
#         [5.4, 6.8, 5.1]  # испытуемый 3
#     ]
#     df = pd.DataFrame(spectra_3x3)
#     df.to_csv('spectra_3x3.csv', index=False)
#
#     spectra_6x5 = np.array([
#         [95.1, 60.6, 45.5, 25.3, 11.2],
#         [100.8, 60.8, 43.9, 24.1, 11.6],
#         [88.2, 59.5, 44.1, 26.8, 11.3],
#         [92.4, 61.2, 46.2, 27.5, 11.8],
#         [85.7, 58.9, 42.8, 23.9, 10.9],
#         [98.3, 62.1, 47.3, 28.2, 12.1]
#     ])
#     df = pd.DataFrame(spectra_6x5)
#     df.to_csv('spectra_6x5.csv', index=False)
#
#     spectra_3factors= np.array([
#         # Фактор 1 (дельта, 1-3 Гц) — каналы 0-2
#         [52.1, 55.2, 48.5, 18.2, 12.5, 8.5, 6.2, 4.5, 3.8, 3.2, 2.8, 2.5],
#         [48.5, 51.2, 45.8, 16.5, 11.2, 7.8, 5.5, 4.2, 3.5, 3.0, 2.6, 2.3],
#         [55.2, 58.5, 52.1, 19.5, 13.8, 9.2, 6.8, 4.9, 4.1, 3.5, 3.0, 2.7],
#
#         # Фактор 2 (тета, 4-7 Гц) — каналы 3-5 (пик на 6 Гц)
#         [8.5, 11.2, 18.5, 32.5, 42.1, 48.5, 35.2, 22.5, 15.2, 10.5, 7.8, 5.5],
#         [7.8, 10.5, 17.2, 30.5, 39.5, 45.8, 33.5, 21.2, 14.5, 9.8, 7.2, 5.2],
#         [9.2, 12.5, 19.8, 34.5, 44.2, 50.5, 37.2, 24.5, 16.5, 11.5, 8.5, 6.0],
#
#         # Фактор 3 (альфа, 8-12 Гц) — каналы 6-8 (пик на 10 Гц)
#         [5.2, 6.5, 8.5, 12.5, 18.5, 28.5, 45.2, 58.5, 52.5, 38.5, 25.5, 18.5],
#         [4.8, 6.0, 7.8, 11.5, 17.2, 26.5, 42.5, 55.2, 49.5, 36.5, 24.2, 17.5],
#         [5.5, 7.0, 9.2, 13.5, 19.8, 29.5, 47.2, 60.5, 54.5, 40.5, 27.2, 19.8]
#     ])
#
#     n_channels = 5
#     n_freqs = 4
#     np.random.seed(42)
#
#     # Базовый фактор (общая активность)
#     F = np.random.randn(n_channels)
#
#     # Каждая частота — линейная комбинация фактора + шум
#     f1 = 0.9 * F + 0.1 * np.random.randn(n_channels)  # высокая связь
#     f2 = 0.8 * F + 0.2 * np.random.randn(n_channels)  # средняя связь
#     f3 = 0.7 * F + 0.3 * np.random.randn(n_channels)  # слабая связь
#     f4 = 0.1 * F + 0.9 * np.random.randn(n_channels)  # почти независима
#     R = np.corrcoef([f1, f2, f3, f4])
#
#     print("Корреляционная матрица:")
#     print(np.round(R, 3))
#
#     spectra_linear = np.column_stack([f1, f2, f3, f4])
#     print('Матрица спекрта:')
#     print(spectra_linear)
#     df = pd.DataFrame(spectra_linear)
#     df.to_csv('spectra_linear.csv', index=False)
#
#     factorAnalyzer = FactorLinearAnalyzer()
#     nonlinearAnalyzer = NonLinearFactorAnalyzer()
#
#     factorAnalyzer.fit(spectra_linear)
#     print('Факторы')
#     print(factorAnalyzer.loadings)
#
#     factorAnalyzer.varimax(True)
#     print('Вращение varimax')
#     print(factorAnalyzer.loadings)
#
#     factorAnalyzer.plot()
#
#     factorAnalyzer.fit(spectra_linear)
#     print('Факторы')
#     print(factorAnalyzer.loadings)
#
#     factorAnalyzer.equamax(0.5)
#     print('Вращение equimax')
#     print(factorAnalyzer.loadings)
#
#     factorAnalyzer.plot()
#
#     # factorAnalyzer.fit(spectra_3factors)
#     # print('Факторы')
#     # print(factorAnalyzer.loadings)
#     # factorAnalyzer.plot()
#
#     factorAnalyzer.fit(spectra_3x3)
#     # nonlinearAnalyzer.fit_transform(spectra_3x3)
#     print('Факторы')
#     print(factorAnalyzer.loadings)
#     # print(nonlinearAnalyzer.get_factors())
#     factorAnalyzer.plot()
#     # nonlinearAnalyzer.plot_factors_scatter()
#     #
#     # factorAnalyzer.fit(spectra_6x5)
#     # print(factorAnalyzer.loadings)
#     # factorAnalyzer.plot()


if __name__ == '__main__':
    print("=" * 60)
    print("Тест 1: Данные с 2 факторами (2D график)")
    print("=" * 60)

    # Генерируем данные с 2 факторами
    np.random.seed(42)
    n_samples = 50
    F1 = np.random.randn(n_samples, 1)
    F2 = np.random.randn(n_samples, 1)

    X_2factors = np.hstack([
        0.9 * F1 + 0.1 * np.random.randn(n_samples, 1),
        0.8 * F1 + 0.2 * np.random.randn(n_samples, 1),
        0.7 * F1 + 0.3 * np.random.randn(n_samples, 1),
        0.9 * F2 + 0.1 * np.random.randn(n_samples, 1),
        0.8 * F2 + 0.2 * np.random.randn(n_samples, 1),
        0.7 * F2 + 0.3 * np.random.randn(n_samples, 1),
    ])

    fa = FactorLinearAnalyzer()
    fa.fit(X_2factors)
    input("Нажмите Enter для продолжения...")

    print("\n" + "=" * 60)
    print("Тест 2: Данные с 4 факторами (Тепловая карта)")
    print("=" * 60)

    # Генерируем данные с 4 факторами
    F3 = np.random.randn(n_samples, 1)
    F4 = np.random.randn(n_samples, 1)

    X_4factors = np.hstack([
        0.9 * F1 + 0.1 * np.random.randn(n_samples, 1),  # Фактор 1
        0.8 * F1 + 0.2 * np.random.randn(n_samples, 1),
        0.7 * F1 + 0.3 * np.random.randn(n_samples, 1),
        0.9 * F2 + 0.1 * np.random.randn(n_samples, 1),  # Фактор 2
        0.8 * F2 + 0.2 * np.random.randn(n_samples, 1),
        0.7 * F2 + 0.3 * np.random.randn(n_samples, 1),
        0.9 * F3 + 0.1 * np.random.randn(n_samples, 1),  # Фактор 3
        0.8 * F3 + 0.2 * np.random.randn(n_samples, 1),
        0.7 * F3 + 0.3 * np.random.randn(n_samples, 1),
        0.9 * F4 + 0.1 * np.random.randn(n_samples, 1),  # Фактор 4
        0.8 * F4 + 0.2 * np.random.randn(n_samples, 1),
        0.7 * F4 + 0.3 * np.random.randn(n_samples, 1),
    ])

    fa2 = FactorLinearAnalyzer()
    fa2.fit(X_4factors)
    input("Нажмите Enter для применения Varimax вращения...")

    # Применяем вращение и график обновится автоматически
    fa2.varimax()

    print("\n" + "=" * 60)
    print("Графики автоматически перестроились в рантайме!")
    print("=" * 60)

    # Держим окна открытыми
    plt.ioff()
    plt.show()