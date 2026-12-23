
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score

data = pd.read_csv('slump_test.data')

data.columns = data.columns.str.strip()

features = [
    'Cement',
    'Slag',
    'Fly ash',
    'Water',
    'SP',
    'Coarse Aggr.',
    'Fine Aggr.'
]

target = 'SLUMP(cm)'

X = data[features]
y = data[target]

np.random.seed(42)

indices = np.random.permutation(len(data))

test_size = int(len(data) * 0.2)

test_indices = indices[:test_size]
train_indices = indices[test_size:]

X_train = X.iloc[train_indices]
X_test = X.iloc[test_indices]

y_train = y.iloc[train_indices]
y_test = y.iloc[test_indices]

print("Количество обучающих строк:", len(X_train))
print("Количество тестовых строк:", len(X_test))


model = make_pipeline(
    StandardScaler(),
    LinearRegression()
)

model.fit(X_train, y_train)

train_score = model.score(X_train, y_train)
test_score = model.score(X_test, y_test)

print("\nЛинейная регрессия")
print("Точность на обучающей выборке:", round(train_score, 4))
print("Точность на тестовой выборке:", round(test_score, 4))


degrees = range(1, 6)

train_scores = []
test_scores = []

for degree in degrees:
    poly_model = make_pipeline(
        PolynomialFeatures(degree=degree, include_bias=False),
        StandardScaler(),
        LinearRegression()
    )

    poly_model.fit(X_train, y_train)

    train_scores.append(poly_model.score(X_train, y_train))
    test_scores.append(poly_model.score(X_test, y_test))

print("\nПолиномиальная регрессия")

for degree, train, test in zip(degrees, train_scores, test_scores):
    print(
        "Степень:", degree,
        "| Обучающая выборка:", round(train, 4),
        "| Тестовая выборка:", round(test, 4)
    )

plt.figure(figsize=(9, 5))
plt.plot(degrees, train_scores, marker='o', label='Обучающая выборка')
plt.plot(degrees, test_scores, marker='o', label='Тестовая выборка')
plt.xlabel('Степень полинома')
plt.ylabel('Точность R2')
plt.title('Зависимость точности от степени полинома')
plt.xticks(list(degrees))
plt.grid()
plt.legend()
plt.show()


alphas = np.logspace(-4, 4, 30)

ridge_train_scores = []
ridge_test_scores = []

for alpha in alphas:
    ridge_model = make_pipeline(
        StandardScaler(),
        Ridge(alpha=alpha)
    )

    ridge_model.fit(X_train, y_train)

    ridge_train_scores.append(ridge_model.score(X_train, y_train))
    ridge_test_scores.append(ridge_model.score(X_test, y_test))

print("\nРегрессия с регуляризацией Ridge")

best_index = np.argmax(ridge_test_scores)

print("Лучший коэффициент регуляризации:", alphas[best_index])
print("Точность на обучающей выборке:",
      round(ridge_train_scores[best_index], 4))
print("Точность на тестовой выборке:",
      round(ridge_test_scores[best_index], 4))

plt.figure(figsize=(9, 5))
plt.semilogx(alphas, ridge_train_scores, marker='o',
             label='Обучающая выборка')
plt.semilogx(alphas, ridge_test_scores, marker='o',
             label='Тестовая выборка')
plt.xlabel('Коэффициент регуляризации')
plt.ylabel('Точность R2')
plt.title('Зависимость точности от коэффициента регуляризации')
plt.grid()
plt.legend()
plt.show()

print("\nИтоговые результаты")

print("Линейная регрессия:")
print("Train:", round(train_score, 4))
print("Test:", round(test_score, 4))

print("\nЛучшая полиномиальная модель:")
best_degree_index = np.argmax(test_scores)
print("Степень:", list(degrees)[best_degree_index])
print("Train:", round(train_scores[best_degree_index], 4))
print("Test:", round(test_scores[best_degree_index], 4))

print("\nЛучшая модель Ridge:")
print("Alpha:", alphas[best_index])
print("Train:", round(ridge_train_scores[best_index], 4))
print("Test:", round(ridge_test_scores[best_index], 4))
