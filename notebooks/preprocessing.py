import pandas as pd
# insert original dataset
df = pd.read_csv("spotify.csv")
print("shape of original dataset:", df.shape)
#Remove unnecessary index column
if "Unnamed: 0" in df.columns:
    df = df.drop(columns=["Unnamed: 0"])
# Handling missing values
text_columns = ["artists", "album_name", "track_name"]
for col in text_columns:
    df[col] = df[col].fillna("Unknown")
# Removing duplicated rows
df = df.drop_duplicates()
#Converting into numeric columns
numeric_columns = [
    "popularity",
    "duration_ms",
    "danceability",
    "energy",
    "key",
    "loudness",
    "mode",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
    "time_signature"
]
for col in numeric_columns:
    # coerce is used to handle invalid values
    df[col] = pd.to_numeric(df[col], errors="coerce")
# Remove records with missing essential values
df = df.dropna(subset=numeric_columns)
#Removing invalid song durations
df = df[df["duration_ms"] > 0]
# Saving the cleaned dataset
df.to_csv("spotify_cleaned.csv", index=False)
print("Cleaned dataset shape:", df.shape)
print("\nMissing values:")
print(df.isnull().sum())
print("\nDuplicate rows:", df.duplicated().sum())

