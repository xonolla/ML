
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from mpl_toolkits.mplot3d import Axes3D

x1_values = np.linspace(-5, 5, 21)
x2_values = np.linspace(-5, 5, 21)

x1, x2 = np.meshgrid(x1_values, x2_values)

y = x2 / (1 + np.exp(-x1))

data = pd.DataFrame({
    'x1': x1.flatten(),
    'x2': x2.flatten(),
    'y': y.flatten()
})

data.to_csv('lab2_data.csv', index=False)

print("Данные из CSV-файла:")
data = pd.read_csv('lab2_data.csv')
print(data.head())

print("\nКоличество строк:", len(data))

print("\nСредние значения:")
print(data.mean())

print("\nМинимальные значения:")
print(data.min())

print("\nМаксимальные значения:")
print(data.max())

mean_x1 = data['x1'].mean()
mean_x2 = data['x2'].mean()

filtered_data = data[
    (data['x1'] < mean_x1) |
    (data['x2'] < mean_x2)
]

filtered_data.to_csv('lab2_filtered.csv', index=False)

print("\nОтфильтрованные данные:")
print(filtered_data.head())

print("\nКоличество отфильтрованных строк:", len(filtered_data))

x1_graph = np.linspace(-5, 5, 100)
x2_constant = 2

y1 = x2_constant / (1 + np.exp(-x1_graph))

plt.figure(figsize=(8, 5))
plt.plot(x1_graph, y1, label='y(x1)')
plt.scatter(x1_graph, y1, s=12)
plt.xlabel('x1')
plt.ylabel('y')
plt.title('График y(x1), x2 = 2')
plt.grid()
plt.legend()
plt.show()

x2_graph = np.linspace(-5, 5, 100)
x1_constant = 1

y2 = x2_graph / (1 + np.exp(-x1_constant))

plt.figure(figsize=(8, 5))
plt.plot(x2_graph, y2, label='y(x2)')
plt.scatter(x2_graph, y2, s=12)
plt.xlabel('x2')
plt.ylabel('y')
plt.title('График y(x2), x1 = 1')
plt.grid()
plt.legend()
plt.show()

fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')

ax.plot_surface(x1, x2, y, cmap='viridis')

ax.set_xlabel('x1')
ax.set_ylabel('x2')
ax.set_zlabel('y')
ax.set_title('График функции y(x1, x2)')

plt.show()
