
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import (
    silhouette_score,
    adjusted_rand_score,
    davies_bouldin_score
)
from sklearn.decomposition import PCA


DATA_FILE = "movement_libras.data"
RANDOM_STATE = 42

if not os.path.exists(DATA_FILE):
    raise FileNotFoundError(
        f"Файл {DATA_FILE} не найден. "
        "Положите его рядом с программой."
    )

data = pd.read_csv(DATA_FILE, header=None)

X = data.iloc[:, :-1].values
y = data.iloc[:, -1].values.astype(int)

print("Размер набора данных:", X.shape)
print("Количество исходных классов:", len(np.unique(y)))

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\nМасштабирование выполнено.")
print("Среднее признаков:", np.round(X_scaled.mean(axis=0)[:5], 4))
print("Стандартное отклонение:", np.round(X_scaled.std(axis=0)[:5], 4))


results = []


def evaluate_model(name, parameters, labels):
    unique_labels = set(labels)
    non_noise_labels = set(labels) - {-1}
    n_clusters = len(non_noise_labels)
    noise_count = int(np.sum(labels == -1))

    if n_clusters >= 2:
        mask = labels != -1

        if len(np.unique(labels[mask])) >= 2:
            silhouette = silhouette_score(
                X_scaled[mask],
                labels[mask]
            )
            davies_bouldin = davies_bouldin_score(
                X_scaled[mask],
                labels[mask]
            )
        else:
            silhouette = np.nan
            davies_bouldin = np.nan
    else:
        silhouette = np.nan
        davies_bouldin = np.nan

    ari = adjusted_rand_score(y, labels)

    results.append({
        "Algorithm": name,
        "Parameters": str(parameters),
        "Clusters": n_clusters,
        "Noise": noise_count,
        "Silhouette": silhouette,
        "ARI": ari,
        "Davies_Bouldin": davies_bouldin
    })

print("\nЭксперименты K-Means")

for k in range(2, 21):
    for init in ["k-means++", "random"]:
        model = KMeans(
            n_clusters=k,
            init=init,
            n_init=20,
            random_state=RANDOM_STATE
        )

        labels = model.fit_predict(X_scaled)

        evaluate_model(
            "K-Means",
            {"k": k, "init": init},
            labels
        )


print("\nЭксперименты Agglomerative Clustering")

for k in range(2, 21):
    for linkage in ["ward", "complete", "average"]:
        model = AgglomerativeClustering(
            n_clusters=k,
            linkage=linkage
        )

        labels = model.fit_predict(X_scaled)

        evaluate_model(
            "Agglomerative",
            {"k": k, "linkage": linkage},
            labels
        )

print("\nЭксперименты DBSCAN")

for eps in [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0]:
    for min_samples in [3, 5, 7, 10, 15]:
        model = DBSCAN(
            eps=eps,
            min_samples=min_samples
        )

        labels = model.fit_predict(X_scaled)

        evaluate_model(
            "DBSCAN",
            {"eps": eps, "min_samples": min_samples},
            labels
        )

results_df = pd.DataFrame(results)

results_df.to_csv(
    "clustering_results.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nВсе результаты экспериментов:")
print(results_df.to_string(index=False))


print("\nЛучшие параметры алгоритмов:")

for algorithm in results_df["Algorithm"].unique():
    subset = results_df[
        results_df["Algorithm"] == algorithm
    ].dropna(subset=["Silhouette"])

    if len(subset) > 0:
        best = subset.loc[subset["Silhouette"].idxmax()]

        print(f"\n{algorithm}")
        print("Параметры:", best["Parameters"])
        print("Количество кластеров:", best["Clusters"])
        print("Silhouette:", round(best["Silhouette"], 4))
        print("ARI:", round(best["ARI"], 4))
        print(
            "Davies-Bouldin:",
            round(best["Davies_Bouldin"], 4)
        )



valid_results = results_df.dropna(subset=["Silhouette"])

best_result = valid_results.loc[
    valid_results["Silhouette"].idxmax()
]

print("\nЛУЧШИЙ РЕЗУЛЬТАТ ПО SILHOUETTE")
print("Алгоритм:", best_result["Algorithm"])
print("Параметры:", best_result["Parameters"])
print("Silhouette:", round(best_result["Silhouette"], 4))
print("ARI:", round(best_result["ARI"], 4))



plt.figure(figsize=(10, 6))

for algorithm in results_df["Algorithm"].unique():
    subset = results_df[
        results_df["Algorithm"] == algorithm
    ].dropna(subset=["Silhouette"])

    plt.scatter(
        [algorithm] * len(subset),
        subset["Silhouette"],
        alpha=0.6,
        label=algorithm
    )

plt.title("Сравнение алгоритмов кластеризации")
plt.ylabel("Silhouette Score")
plt.xlabel("Алгоритм")
plt.grid()
plt.tight_layout()
plt.savefig("comparison_algorithms.png")
plt.show()


kmeans_results = results_df[
    results_df["Algorithm"] == "K-Means"
].copy()

kmeans_results["k"] = kmeans_results[
    "Parameters"
].str.extract(r"'k': (\d+)").astype(float)

plt.figure(figsize=(10, 6))

for init in ["k-means++", "random"]:
    subset = kmeans_results[
        kmeans_results["Parameters"].str.contains(init)
    ]

    grouped = subset.groupby("k")["Silhouette"].mean()
    plt.plot(
        grouped.index,
        grouped.values,
        marker="o",
        label=init
    )
plt.title("Зависимость качества K-Means от числа кластеров")
plt.xlabel("Количество кластеров")
plt.ylabel("Silhouette Score")
plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig("kmeans_experiment.png")
plt.show()

agg_results = results_df[
    results_df["Algorithm"] == "Agglomerative"
].copy()

agg_results["k"] = agg_results[
    "Parameters"
].str.extract(r"'k': (\d+)").astype(float)

plt.figure(figsize=(10, 6))

for linkage in ["ward", "complete", "average"]:
    subset = agg_results[
        agg_results["Parameters"].str.contains(linkage)
    ]

    grouped = subset.groupby("k")["Silhouette"].mean()

    plt.plot(
        grouped.index,
        grouped.values,
        marker="o",
        label=linkage
    )
plt.title("Agglomerative Clustering: выбор linkage")
plt.xlabel("Количество кластеров")
plt.ylabel("Silhouette Score")
plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig("agglomerative_experiment.png")
plt.show()

dbscan_results = results_df[
    results_df["Algorithm"] == "DBSCAN"
].copy()

plt.figure(figsize=(10, 6))

for min_samples in [3, 5, 7, 10, 15]:
    subset = dbscan_results[
        dbscan_results["Parameters"].str.contains(
            f"'min_samples': {min_samples}"
        )
    ]

    eps_values = subset["Parameters"].str.extract(
        r"'eps': ([\d.]+)"
    )[0].astype(float)

    plt.plot(
        eps_values,
        subset["Silhouette"],
        marker="o",
        label=f"min_samples={min_samples}"
    )
plt.title("DBSCAN: влияние параметров")
plt.xlabel("eps")
plt.ylabel("Silhouette Score")
plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig("dbscan_experiment.png")
plt.show()

if best_result["Algorithm"] == "K-Means":
    params = eval(best_result["Parameters"])
    best_model = KMeans(
        n_clusters=params["k"],
        init=params["init"],
        n_init=20,
        random_state=RANDOM_STATE
    )
elif best_result["Algorithm"] == "Agglomerative":
    params = eval(best_result["Parameters"])
    best_model = AgglomerativeClustering(
        n_clusters=params["k"],
        linkage=params["linkage"]
    )
else:
    params = eval(best_result["Parameters"])
    best_model = DBSCAN(
        eps=params["eps"],
        min_samples=params["min_samples"]
    )
best_labels = best_model.fit_predict(X_scaled)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(10, 7))

scatter = plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=best_labels,
    cmap="tab20",
    s=40
)
plt.title(
    f"Результат кластеризации: {best_result['Algorithm']}"
)
plt.xlabel("Первая главная компонента")
plt.ylabel("Вторая главная компонента")
plt.colorbar(scatter, label="Номер кластера")
plt.grid()
plt.tight_layout()
plt.savefig("best_clustering_pca.png")
plt.show()
plt.figure(figsize=(10, 7))

scatter = plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=y,
    cmap="tab20",
    s=40
)
plt.title("Исходные классы Libras Movement")
plt.xlabel("Первая главная компонента")
plt.ylabel("Вторая главная компонента")
plt.colorbar(scatter, label="Исходный класс")
plt.grid()
plt.tight_layout()
plt.savefig("original_classes_pca.png")
plt.show()
print("\nРабота программы завершена.")
print("Результаты сохранены в clustering_results.csv")
print("Графики сохранены в текущей папке.")
