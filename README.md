# 🎮 Genre-Based Game Recommendation System

A **Machine Learning-powered** game recommendation web application built with
**Python, Streamlit, and Scikit-learn** using a **Content-Based Filtering**
approach with the **K-Nearest Neighbors (KNN)** algorithm.

---

## 📁 Project Structure

```
game_recommender/
│
├── app.py               ← Main Streamlit application (all code here)
├── requirements.txt     ← Python dependencies
├── README.md            ← This file
└── images/              ← (Optional) local image folder
```

---

## ⚙️ Setup & Installation

### 1. Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the application
```bash
streamlit run app.py
```

The app opens automatically at **http://localhost:8501**

---

## 🤖 Machine Learning Pipeline

| Step | Technique | Purpose |
|------|-----------|---------|
| Data Loading | Pandas DataFrame | 30 curated games |
| Null Removal | `dropna()` | Remove incomplete rows |
| Duplicate Removal | `drop_duplicates()` | Remove repeated games |
| Genre Cleaning | Regex + `.lower()` | Normalise text features |
| Feature Extraction | `CountVectorizer` | Convert genres → numeric matrix |
| Label Encoding | `LabelEncoder` | Encode genre labels |
| Train/Test Split | `train_test_split` | 80% train, 20% test |
| Classifier | `KNeighborsClassifier` | K=5, Euclidean distance |
| Evaluation | `accuracy_score` | Displayed on UI |

---

## 🎨 Features

- **Genre-based recommendations** via KNN content-based filtering
- **Game cards** with image, rating, description, system requirements, platform
- **Search functionality** by game name or genre keyword
- **Top-rated games** section
- **Model info page** with accuracy badge and ML pipeline steps
- **Modern gaming-dark UI** with neon accent colors
- **Dataset statistics** – total games, genres, average rating, accuracy
- **Loading spinners** and success messages

---

## 📊 Dataset

30 hand-curated games across genres:
`Action` `RPG` `FPS` `Strategy` `Horror` `Indie` `Simulation`
`Sports` `Racing` `Adventure` `Multiplayer` `Roguelike` and more.

---

## 🛠️ Tech Stack

- **Python 3.10+**
- **Streamlit** – web UI framework
- **Scikit-learn** – ML algorithms (KNN, CountVectorizer, LabelEncoder)
- **Pandas** – data manipulation
- **NumPy** – numerical computing
