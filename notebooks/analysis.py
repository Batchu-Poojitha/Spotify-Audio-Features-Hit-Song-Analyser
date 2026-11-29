import pandas as pd
# insert cleaned dataset
df = pd.read_csv("spotify_cleaned.csv")
# shape of dataset
print("Dataset Shape:", df.shape)
# First five records in the dataset
print("\nFirst 5 Songs:")
print(df.head())
# information of dataset
print("\nDataset Information:")
df.info()
# Statistical information of the dataset
print("\nStatistical Summary:")
print(df.describe())
# to Check if there are any missing values
print("\nMissing Values:")
print(df.isnull().sum())
# to Check duplicate records
print("\nDuplicate Records:", df.duplicated().sum())
# Number of unique genres
print("\nNumber of Genres:", df["track_genre"].nunique())
# 8. Most common genres
print("\nTop 10 Genres:")
print(df["track_genre"].value_counts().head(10))