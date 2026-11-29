import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("spotify_cleaned.csv")

# Popularity distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["popularity"], bins=20, kde=True)
plt.title("Distribution of Song Popularity")
plt.xlabel("Popularity")
plt.ylabel("Number of Songs")
plt.show()

# Danceability vs Energy
plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=df.sample(3000, random_state=42),
    x="danceability",
    y="energy",
    hue="popularity",
    palette="viridis"
)
plt.title("Danceability vs Energy")
plt.show()

# Average popularity by genre
genre_popularity = (
    df.groupby("track_genre")["popularity"]
    .mean()
    .sort_values(ascending=False)
    .head(10)
)

plt.figure(figsize=(10, 5))
genre_popularity.plot(kind="bar")
plt.title("Top 10 Genres by Average Popularity")
plt.xlabel("Genre")
plt.ylabel("Average Popularity")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()