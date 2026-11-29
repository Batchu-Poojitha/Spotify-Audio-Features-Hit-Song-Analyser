import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load clustered dataset
df = pd.read_csv("spotify_clustered.csv")

# Select a sample for faster plotting
sample = df.sample(5000, random_state=42)

# Set graph style
sns.set_style("whitegrid")

# Graph 1: Danceability vs Energy
plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=sample,
    x="danceability",
    y="energy",
    hue="cluster",
    palette="viridis",
    alpha=0.7
)

plt.title("Spotify Songs - K-Means Clusters")
plt.xlabel("Danceability")
plt.ylabel("Energy")
plt.legend(title="Cluster")
plt.tight_layout()
plt.show()


# Graph 2: Cluster distribution
plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="cluster",
    hue="cluster",
    palette="viridis",
    legend=False
)

plt.title("Number of Songs in Each Cluster")
plt.xlabel("Cluster")
plt.ylabel("Number of Songs")
plt.tight_layout()
plt.show()


# Graph 3: Average audio features
features = [
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo"
]

cluster_means = df.groupby("cluster")[features].mean()

plt.figure(figsize=(12, 6))

sns.heatmap(
    cluster_means,
    annot=True,
    cmap="YlGnBu",
    fmt=".2f"
)

plt.title("Average Audio Features Across Clusters")
plt.tight_layout()
plt.show()

print("Cluster visualization completed!")