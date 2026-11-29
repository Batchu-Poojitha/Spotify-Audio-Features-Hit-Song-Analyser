# Spotify Audio Features & Hit Song Analyzer

A Data Science and Machine Learning project that analyzes Spotify songs, explores audio features, groups similar tracks using K-Means clustering, and predicts song popularity through an interactive Streamlit dashboard.

## 1. Problem Statement
Understanding why some songs become popular is challenging because music contains many different audio characteristics. This project analyzes Spotify song features to identify patterns, explore relationships between musical attributes and popularity, and group similar songs using machine learning.

## 2. Dataset Information
- **Dataset:** Spotify Songs Dataset
- **Format:** CSV (spotify.csv)
- **Features analyzed:** Danceability, Energy, Tempo, Loudness and Popularity.
- **Purpose:** Used for data cleaning, visualization, clustering and popularity prediction.

## 3. Libraries and Tools Used
- **Python:** Main programming language.
- **Pandas & NumPy:** Data cleaning and numerical operations.
- **Matplotlib & Seaborn:** Data visualization.
- **Scikit-learn:** Machine learning and model evaluation.
- **Streamlit:** Interactive dashboard.
- **VS Code:** Development environment.
- **Git & GitHub:** Version control and project hosting.

## 4. Methodology
1. Dataset collection and loading.
2. Data cleaning and preprocessing.
3. Exploratory Data Analysis (EDA).
4. Audio feature and genre analysis.
5. K-Means clustering to group similar songs.
6. Regression model for popularity prediction.
7. Model evaluation and Streamlit dashboard development.

## 5. Key Results

The popularity prediction model achieved:

MAE: 10.93
MSE: 235.21
RMSE: 15.34
R² Score: 0.531

The model explains approximately 53.1% of the variation in popularity scores on the test data.

## 6. Repository Structure

text
Spotify-Audio-Features-Hit-Song-Analyzer/

data/ - datasource link and column documentation             
notebooks/ - step by step jupiter/colab notebooks      
src/  - streamlit web application               
docs/ - final project report and ppt                
README.md
requirements.txt
.gitignore


## 7. How to Run Locally

Step 1: Clone the repository
git clone YOUR-REPOSITORY-URL


Step 2: Open the project
cd Spotify-Audio-Features-Hit-Song-Analyzer

Step 3: Install dependencies
pip install -r requirements.txt

Step 4: Run the Streamlit application
streamlit run src/app.py

