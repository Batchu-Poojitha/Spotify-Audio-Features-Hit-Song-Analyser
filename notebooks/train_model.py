import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# Step 1: Load cleaned dataset
df = pd.read_csv("spotify_cleaned.csv")

# Step 2: Select audio features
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

X = df[features]

# Step 3: Scale the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Step 4: Create K-Means model
kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

# Step 5: Train model
df["cluster"] = kmeans.fit_predict(X_scaled)

# Step 6: Display cluster counts
print("Songs in each cluster:")
print(df["cluster"].value_counts().sort_index())

# Step 7: Display cluster characteristics
print("\nCluster Analysis:")
print(df.groupby("cluster")[features].mean().round(2))

# Step 8: Save clustered dataset
df.to_csv("spotify_clustered.csv", index=False)

print("\nClustering completed successfully!")