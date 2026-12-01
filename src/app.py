from pathlib import Path
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

# PAGE CONFIGURATION
st.set_page_config(
    page_title="Spotify Hit Analyzer",
    page_icon="🎵",
    layout="wide",
)

FEATURE_COLS = [
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
]


def resolve_folder(folder_name: str) -> Path:
    """Find folder_name either alongside app.py or one level above it."""
    here = Path(__file__).resolve().parent
    for candidate in (here / folder_name, here.parent / folder_name):
        if candidate.exists():
            return candidate
    return here / folder_name


DATA_DIR = resolve_folder("data")
MODELS_DIR = resolve_folder("models")


# LOAD DATA AND MODEL
@st.cache_data
def load_data():
    return pd.read_csv(DATA_DIR / "spotify_cleaned.csv")


@st.cache_data
def load_clustered_data():
    return pd.read_csv(DATA_DIR / "spotify_clustered.csv")


@st.cache_resource
def load_model(data: pd.DataFrame):
    model_path = MODELS_DIR / "popularity_model.pkl"
    if model_path.exists():
        return joblib.load(model_path)

    train_df = data.dropna(subset=FEATURE_COLS + ["popularity"])
    X = train_df[FEATURE_COLS]
    y = train_df["popularity"]
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model_instance = RandomForestRegressor(
        n_estimators=50,
        max_depth=12,
        n_jobs=-1,
        random_state=42,
    )
    model_instance.fit(X_train, y_train)
    return model_instance


df = load_data()
clustered_df = load_clustered_data()
model = load_model(df)

# SIDEBAR NAVIGATION
st.sidebar.title("🎵 Spotify Analyzer")
st.sidebar.caption("Explore your music data")

if "page" not in st.session_state:
    st.session_state.page = "Dashboard"

pages = [
    "Dashboard",
    "Music Analysis",
    "Explore Songs",
    "Song Clusters",
    "Popularity Prediction",
    "Feature Importance",
]

for item in pages:
    if st.sidebar.button(
        item,
        use_container_width=True,
        type="primary" if st.session_state.page == item else "secondary",
    ):
        st.session_state.page = item

page = st.session_state.page

# DASHBOARD PAGE
if page == "Dashboard":
    st.title("🎵 Spotify Audio Features & Hit Song Analyzer")
    st.write("Explore music trends, audio features and song popularity.")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Songs", f"{len(df):,}")
    col2.metric("Average Popularity", round(df["popularity"].mean(), 2))
    col3.metric("Average Danceability", round(df["danceability"].mean(), 2))
    col4.metric("Average Energy", round(df["energy"].mean(), 2))

    st.subheader("Song Popularity Distribution")
    fig = px.histogram(
        df,
        x="popularity",
        nbins=30,
        title="Popularity Distribution",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Danceability vs Energy")
    sample = df.sample(min(3000, len(df)), random_state=42)
    fig = px.scatter(
        sample,
        x="danceability",
        y="energy",
        color="popularity",
        title="Audio Feature Relationship",
    )
    st.plotly_chart(fig, use_container_width=True)

# MUSIC ANALYSIS PAGE
elif page == "Music Analysis":
    st.title("🎚️ Music Audio Analysis")
    feature = st.selectbox(
        "Select Audio Feature",
        [
            "danceability",
            "energy",
            "tempo",
            "loudness",
            "valence",
            "acousticness",
        ],
    )
    st.metric(
        f"Average {feature.title()}",
        round(df[feature].mean(), 2),
    )
    fig = px.histogram(
        df,
        x=feature,
        nbins=30,
        title=f"{feature.title()} Distribution",
    )
    st.plotly_chart(fig, use_container_width=True)

# EXPLORE SONGS PAGE
elif page == "Explore Songs":
    st.title("🔍 Explore Songs")
    genres = ["All"] + sorted(df["track_genre"].dropna().unique().tolist())
    selected_genre = st.selectbox(
        "Select Genre",
        genres,
    )
    filtered_df = df.copy()
    if selected_genre != "All":
        filtered_df = filtered_df[
            filtered_df["track_genre"] == selected_genre
        ]
    st.write(f"Songs found: {len(filtered_df):,}")
    st.dataframe(
        filtered_df[
            ["track_name", "artists", "track_genre", "popularity"]
        ].head(500),
        use_container_width=True,
    )

# SONG CLUSTERS PAGE
elif page == "Song Clusters":
    st.title("🎼 Song Clustering")
    fig = px.scatter(
        clustered_df.sample(
            min(3000, len(clustered_df)),
            random_state=42,
        ),
        x="danceability",
        y="energy",
        color="cluster",
        title="K-Means Song Clusters",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Average Audio Features by Cluster")
    cluster_means = clustered_df.groupby("cluster")[FEATURE_COLS].mean()
    fig = px.imshow(
        cluster_means,
        text_auto=".2f",
        aspect="auto",
        title="Cluster Feature Comparison",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Cluster Distribution")
    counts = clustered_df["cluster"].value_counts().sort_index()
    fig = px.bar(
        x=counts.index.astype(str),
        y=counts.values,
        labels={"x": "Cluster", "y": "Number of Songs"},
    )
    st.plotly_chart(fig, use_container_width=True)

# POPULARITY PREDICTION PAGE
elif page == "Popularity Prediction":
    st.title("Song Popularity Predictor")
    st.write("Enter audio features to estimate popularity.")
    with st.form("prediction_form"):
        danceability = st.slider("Danceability", 0.0, 1.0, 0.5)
        energy = st.slider("Energy", 0.0, 1.0, 0.5)
        loudness = st.slider("Loudness", -50.0, 5.0, -5.0)
        speechiness = st.slider("Speechiness", 0.0, 1.0, 0.1)
        acousticness = st.slider("Acousticness", 0.0, 1.0, 0.5)
        instrumentalness = st.slider("Instrumentalness", 0.0, 1.0, 0.0)
        liveness = st.slider("Liveness", 0.0, 1.0, 0.2)
        valence = st.slider("Valence", 0.0, 1.0, 0.5)
        tempo = st.slider("Tempo (BPM)", 0.0, 250.0, 120.0)
        submitted = st.form_submit_button("Predict Popularity")

    if submitted:
        input_data = pd.DataFrame([{
            "danceability": danceability,
            "energy": energy,
            "loudness": loudness,
            "speechiness": speechiness,
            "acousticness": acousticness,
            "instrumentalness": instrumentalness,
            "liveness": liveness,
            "valence": valence,
            "tempo": tempo,
        }])
        prediction = model.predict(input_data)[0]
        prediction = max(0, min(100, prediction))
        st.success(
            f"Estimated Popularity: {prediction:.2f}/100"
        )
        st.caption(
            "This is a machine-learning estimate, not a guarantee of a song's success."
        )

# FEATURE IMPORTANCE PAGE
elif page == "Feature Importance":
    st.title("📊 Feature Importance")
    importance_df = pd.DataFrame({
        "Feature": FEATURE_COLS,
        "Importance": model.feature_importances_,
    }).sort_values("Importance", ascending=True)
    fig = px.bar(
        importance_df,
        x="Importance",
        y="Feature",
        orientation="h",
        title="Audio Feature Importance",
    )
    st.plotly_chart(fig, use_container_width=True)
