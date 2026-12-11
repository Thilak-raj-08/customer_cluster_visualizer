import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans


# Load dataset
data = pd.read_csv("customer_clustering_data.csv")

features = ["Annual_Income", "Spending_Score"]
X = data[features]

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Create K-Means model
k = 3

kmeans = KMeans(
    n_clusters=k,
    random_state=42,
    n_init=10
)

data["Cluster"] = kmeans.fit_predict(X_scaled)

# Convert centroids back to original scale
centroids = scaler.inverse_transform(kmeans.cluster_centers_)

centroid_table = pd.DataFrame(
    centroids,
    columns=features
)

print("First ten customers with cluster labels:")
print(data.head(10))

print("\nNumber of customers in each cluster:")
print(data["Cluster"].value_counts().sort_index())

print("\nCluster centroids:")
print(centroid_table.round(2))

# Create scatter plot
plt.figure(figsize=(10, 7))

colors = ["steelblue", "darkorange", "seagreen"]

for cluster in sorted(data["Cluster"].unique()):
    cluster_data = data[data["Cluster"] == cluster]

    plt.scatter(
        cluster_data["Annual_Income"],
        cluster_data["Spending_Score"],
        color=colors[cluster],
        label=f"Cluster {cluster}",
        alpha=0.75,
        edgecolor="black",
        linewidth=0.3
    )

# Plot centroids
plt.scatter(
    centroid_table["Annual_Income"],
    centroid_table["Spending_Score"],
    color="red",
    marker="X",
    s=300,
    edgecolor="black",
    linewidth=1.5,
    label="Centroids"
)

# Add centroid labels
for cluster, row in centroid_table.iterrows():
    plt.annotate(
        f"C{cluster}",
        (row["Annual_Income"], row["Spending_Score"]),
        xytext=(8, 8),
        textcoords="offset points",
        fontsize=11,
        fontweight="bold"
    )

plt.title("Customer Clusters with K-Means Centroids")
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

# Required filename
plt.savefig("customer_clusters.png", dpi=300)
plt.show()

# Save labelled dataset
data.to_csv("customer_clusters_visualized.csv", index=False)

# Save centroid table
centroid_table.to_csv("cluster_centroids.csv", index_label="Cluster")

# Create observation report
with open("cluster_observations.txt", "w") as file:
    file.write("Customer Cluster Observation Report\n")
    file.write("=" * 40 + "\n\n")

    for cluster, row in centroid_table.iterrows():
        count = int((data["Cluster"] == cluster).sum())

        file.write(f"Cluster {cluster}\n")
        file.write(f"Customer count: {count}\n")
        file.write(
            f"Average annual income: {row['Annual_Income']:.2f}\n"
        )
        file.write(
            f"Average spending score: {row['Spending_Score']:.2f}\n"
        )

        if row["Annual_Income"] >= data["Annual_Income"].median() and \
           row["Spending_Score"] >= data["Spending_Score"].median():
            observation = "Higher-income customers with higher spending."

        elif row["Annual_Income"] >= data["Annual_Income"].median() and \
             row["Spending_Score"] < data["Spending_Score"].median():
            observation = "Higher-income customers with lower spending."

        elif row["Annual_Income"] < data["Annual_Income"].median() and \
             row["Spending_Score"] >= data["Spending_Score"].median():
            observation = "Lower-income customers with higher spending."

        else:
            observation = "Lower-income customers with lower spending."

        file.write(f"Observation: {observation}\n\n")

print("\nSaved files:")
print("- customer_clusters.png")
print("- customer_clusters_visualized.csv")
print("- cluster_centroids.csv")
print("- cluster_observations.txt")