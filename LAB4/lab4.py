
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

data = pd.read_csv(
    'data_banknote_authentication.txt',
    header=None,
    names=['Variance', 'Skewness', 'Curtosis', 'Entropy', 'Class']
)

X = data.drop('Class', axis=1).values
y = data['Class'].values

np.random.seed(42)

train_indices = []
val_indices = []
test_indices = []

for cls in np.unique(y):
    indices = np.where(y == cls)[0]
    np.random.shuffle(indices)

    n = len(indices)
    train_end = int(n * 0.6)
    val_end = int(n * 0.8)

    train_indices.extend(indices[:train_end])
    val_indices.extend(indices[train_end:val_end])
    test_indices.extend(indices[val_end:])

np.random.shuffle(train_indices)
np.random.shuffle(val_indices)
np.random.shuffle(test_indices)

X_train = X[train_indices]
X_val = X[val_indices]
X_test = X[test_indices]

y_train = y[train_indices]
y_val = y[val_indices]
y_test = y[test_indices]

print("Размер обучающей выборки:", len(X_train))
print("Размер проверочной выборки:", len(X_val))
print("Размер тестовой выборки:", len(X_test))

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)


perceptron = Perceptron(
    eta0=0.01,
    alpha=0.0001,
    max_iter=2000,
    random_state=42
)

perceptron.fit(X_train, y_train)

predictions = perceptron.predict(X_test)

print("\nPerceptron")
print("Точность:", round(accuracy_score(y_test, predictions), 4))


learning_rates = [0.001, 0.01, 0.1, 1.0]
alphas = [0.0001, 0.001, 0.01, 0.1]

perceptron_results = []

for lr in learning_rates:
    for alpha in alphas:
        model = Perceptron(
            eta0=lr,
            alpha=alpha,
            max_iter=2000,
            random_state=42
        )

        model.fit(X_train, y_train)

        train_score = model.score(X_train, y_train)
        val_score = model.score(X_val, y_val)

        perceptron_results.append(
            (lr, alpha, train_score, val_score)
        )

best_perceptron = max(
    perceptron_results,
    key=lambda x: x[3]
)

print("\nЛучшие параметры Perceptron:")
print("Коэффициент обучения:", best_perceptron[0])
print("Регуляризация:", best_perceptron[1])
print("Точность обучения:", round(best_perceptron[2], 4))
print("Точность проверки:", round(best_perceptron[3], 4))

best_perceptron_model = Perceptron(
    eta0=best_perceptron[0],
    alpha=best_perceptron[1],
    max_iter=2000,
    random_state=42
)

best_perceptron_model.fit(X_train, y_train)

print("Точность Perceptron на тесте:",
      round(best_perceptron_model.score(X_test, y_test), 4))

learning_rates = [0.001, 0.01, 0.1]
alphas = [0.0001, 0.001, 0.01]
solvers = ['adam', 'sgd', 'lbfgs']

mlp_results = []

for solver in solvers:
    for lr in learning_rates:
        for alpha in alphas:
            model = MLPClassifier(
                hidden_layer_sizes=(50, 25),
                activation='relu',
                solver=solver,
                learning_rate_init=lr,
                alpha=alpha,
                max_iter=1500,
                early_stopping=(solver != 'lbfgs'),
                random_state=42
            )

            model.fit(X_train, y_train)

            train_score = model.score(X_train, y_train)
            val_score = model.score(X_val, y_val)

            mlp_results.append(
                (solver, lr, alpha, train_score, val_score)
            )

            print(
                "Solver:", solver,
                "| Learning rate:", lr,
                "| Alpha:", alpha,
                "| Train:", round(train_score, 4),
                "| Validation:", round(val_score, 4)
            )


best_mlp = max(
    mlp_results,
    key=lambda x: x[4]
)

print("\nЛучшие параметры MLPClassifier:")
print("Функция оптимизации:", best_mlp[0])
print("Коэффициент обучения:", best_mlp[1])
print("Регуляризация:", best_mlp[2])
print("Точность обучения:", round(best_mlp[3], 4))
print("Точность проверки:", round(best_mlp[4], 4))


best_mlp_model = MLPClassifier(
    hidden_layer_sizes=(50, 25),
    activation='relu',
    solver=best_mlp[0],
    learning_rate_init=best_mlp[1],
    alpha=best_mlp[2],
    max_iter=1500,
    early_stopping=(best_mlp[0] != 'lbfgs'),
    random_state=42
)

best_mlp_model.fit(X_train, y_train)

mlp_test_score = best_mlp_model.score(X_test, y_test)

print("\nТочность MLPClassifier на тесте:",
      round(mlp_test_score, 4))


plt.figure(figsize=(9, 5))

for solver in solvers:
    results = [
        r for r in mlp_results
        if r[0] == solver and r[2] == 0.0001
    ]

    plt.plot(
        [r[1] for r in results],
        [r[4] for r in results],
        marker='o',
        label=solver
    )

plt.xscale('log')
plt.xlabel('Коэффициент обучения')
plt.ylabel('Точность')
plt.title('Зависимость точности от коэффициента обучения')
plt.grid()
plt.legend()
plt.show()

plt.figure(figsize=(9, 5))

for solver in solvers:
    results = [
        r for r in mlp_results
        if r[0] == solver and r[1] == 0.001
    ]

    plt.plot(
        [r[2] for r in results],
        [r[4] for r in results],
        marker='o',
        label=solver
    )

plt.xscale('log')
plt.xlabel('Коэффициент регуляризации')
plt.ylabel('Точность')
plt.title('Зависимость точности от регуляризации')
plt.grid()
plt.legend()
plt.show()

solver_scores = {}

for solver in solvers:
    scores = [
        r[4] for r in mlp_results
        if r[0] == solver
    ]

    solver_scores[solver] = max(scores)

plt.figure(figsize=(8, 5))
plt.bar(solver_scores.keys(), solver_scores.values())
plt.xlabel('Функция оптимизации')
plt.ylabel('Лучшая точность')
plt.title('Сравнение функций оптимизации')
plt.grid(axis='y')
plt.show()

print("\nСравнение моделей")
print("Perceptron:",
      round(best_perceptron_model.score(X_test, y_test), 4))
print("MLPClassifier:",
      round(mlp_test_score, 4))
