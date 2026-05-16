"""
╔══════════════════════════════════════════════════════════════╗
║        Genre-Based Game Recommendation System                ║
║        Machine Learning | KNN | Content-Based Filtering      ║
╚══════════════════════════════════════════════════════════════╝

This application recommends video games to users based on their
preferred genres using a Content-Based Filtering approach with
K-Nearest Neighbors (KNN) algorithm.

Author  : Game Recommender AI
Tech    : Python, Streamlit, Scikit-learn
"""

# ─── Standard Library ─────────────────────────────────────────
import time
import re

# ─── Third-Party Libraries ────────────────────────────────────
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder

# ══════════════════════════════════════════════════════════════
#  PAGE CONFIG  (must be first Streamlit call)
# ══════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="GameRec | Genre-Based Recommender",
    page_icon="🎮",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════
#  CUSTOM CSS  – Gaming-Dark Neon Theme
# ══════════════════════════════════════════════════════════════
st.markdown("""
<style>
/* ── Google Fonts ────────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Rajdhani:wght@400;600;700&family=Exo+2:wght@300;400;600;800&family=Share+Tech+Mono&display=swap');

/* ── Root Variables ──────────────────────────────────────── */
:root {
    --bg-primary:   #050a14;
    --bg-card:      #0d1526;
    --bg-card2:     #111d35;
    --accent:       #00f0ff;
    --accent2:      #7c3aed;
    --accent3:      #f59e0b;
    --text-main:    #e2e8f0;
    --text-muted:   #64748b;
    --border:       rgba(0,240,255,0.18);
    --glow:         0 0 18px rgba(0,240,255,0.35);
    --glow2:        0 0 18px rgba(124,58,237,0.4);
}

/* ── Global Reset ────────────────────────────────────────── */
html, body, [class*="css"] {
    font-family: 'Exo 2', sans-serif;
    background-color: var(--bg-primary) !important;
    color: var(--text-main);
}

/* ── Hide Streamlit Branding ─────────────────────────────── */
#MainMenu, footer, header {visibility: hidden;}
.block-container {
    padding-top: 1rem !important;
    padding-bottom: 2rem !important;
    max-width: 1280px;
}

/* ── Scrollbar ───────────────────────────────────────────── */
::-webkit-scrollbar {width:6px;}
::-webkit-scrollbar-track {background: var(--bg-primary);}
::-webkit-scrollbar-thumb {background: var(--accent2); border-radius:4px;}

/* ── Sidebar ─────────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #080f1e 0%, #0d1830 100%) !important;
    border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] * {color: var(--text-main);}

/* ── Buttons ─────────────────────────────────────────────── */
.stButton > button {
    background: linear-gradient(135deg, #00c6ff, #7c3aed) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Rajdhani', sans-serif !important;
    font-size: 1.05rem !important;
    font-weight: 700 !important;
    letter-spacing: 1px !important;
    padding: 0.55rem 1.6rem !important;
    transition: all 0.25s ease !important;
    box-shadow: 0 0 14px rgba(0,198,255,0.35) !important;
    text-transform: uppercase !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 0 28px rgba(0,198,255,0.6) !important;
}

/* ── Selectbox ───────────────────────────────────────────── */
.stSelectbox > div > div {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text-main) !important;
}

/* ── Text Input ──────────────────────────────────────────── */
.stTextInput > div > div > input {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text-main) !important;
}
.stTextInput > div > div > input:focus {
    border-color: var(--accent) !important;
    box-shadow: var(--glow) !important;
}

/* ── Metrics ─────────────────────────────────────────────── */
[data-testid="metric-container"] {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1rem 1.2rem;
    box-shadow: var(--glow2);
}
[data-testid="metric-container"] label {
    color: var(--text-muted) !important;
    font-size: 0.8rem !important;
    letter-spacing: 1px !important;
    text-transform: uppercase;
}
[data-testid="metric-container"] [data-testid="stMetricValue"] {
    color: var(--accent) !important;
    font-family: 'Share Tech Mono', monospace !important;
    font-size: 1.7rem !important;
}

/* ── Divider ─────────────────────────────────────────────── */
hr {border-color: var(--border) !important;}

/* ── Spinner ─────────────────────────────────────────────── */
.stSpinner > div {border-top-color: var(--accent) !important;}

/* ── Success/Info/Warning Alerts ─────────────────────────── */
.stSuccess, .stInfo, .stWarning {
    border-radius: 10px !important;
    border: none !important;
}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  DATASET  –  Loads from games_dataset.csv (1050+ games)
# ══════════════════════════════════════════════════════════════
@st.cache_data
def load_dataset() -> pd.DataFrame:
    """
    Loads the game dataset from games_dataset.csv.
    The CSV must be in the same folder as app.py.
    Contains 1050+ games across 50+ genre combinations.
    """
    import os

    csv_path = os.path.join(os.path.dirname(__file__), "games_dataset.csv")

    if not os.path.exists(csv_path):
        st.error("❌ games_dataset.csv not found! Make sure it is in the same folder as app.py")
        st.stop()

    df = pd.read_csv(csv_path)
    return df


# ══════════════════════════════════════════════════════════════
#  DATA PREPROCESSING
# ══════════════════════════════════════════════════════════════
@st.cache_data
def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and preprocess the raw game dataset.

    Steps:
      1. Remove null values
      2. Remove duplicates
      3. Clean genre text (lowercase, strip extra spaces)
      4. Clamp rating to [0, 5]
    """
    # Step 1 – Drop rows with any missing value
    df = df.dropna()

    # Step 2 – Remove exact duplicate rows
    df = df.drop_duplicates(subset=["name"])

    # Step 3 – Normalise genre text
    df["genres_clean"] = (
    df["genres"]
    .str.lower()
    .str.replace(";", " ", regex=False)
    .str.strip()
    .apply(lambda g: re.sub(r"\s+", " ", g))
    .apply(lambda g: re.sub(r"[^a-z0-9 ]", "", g))
)

    # Step 4 – Clamp ratings
    df["rating"] = df["rating"].clip(0, 5)

    # Step 5 – Primary genre label (first word in genre string)
    df["primary_genre"] = df["genres"].apply(
    lambda g: str(g).split(";")[0].strip()
)

    df = df.reset_index(drop=True)
    return df


# ══════════════════════════════════════════════════════════════
#  ML MODEL TRAINING  (CountVectorizer + KNN)
# ══════════════════════════════════════════════════════════════
@st.cache_resource
def train_model(df: pd.DataFrame):
    """
    Train a KNN classifier using genre text features.

    Pipeline:
      CountVectorizer  →  feature matrix X
      LabelEncoder     →  integer labels  y
      Train/Test split → 80 % train, 20 % test
      KNN (k=5)        →  fitted classifier
    Returns:
      vectorizer, classifier, accuracy (float), X_test, y_test
    """
    # ── Feature Extraction via CountVectorizer ────────────────
    vectorizer = CountVectorizer()
    X = vectorizer.fit_transform(df["genres_clean"]).toarray()

    # ── Label Encoding ────────────────────────────────────────
    le = LabelEncoder()
    y = le.fit_transform(df["primary_genre"])

    # ── Train / Test Split  (80 / 20) ─────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    # ── KNN Classifier ────────────────────────────────────────
    k = min(5, len(X_train))          # guard against tiny datasets
    knn = KNeighborsClassifier(n_neighbors=k, metric="euclidean")
    knn.fit(X_train, y_train)

    # ── Accuracy ──────────────────────────────────────────────
    y_pred   = knn.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    return vectorizer, knn, le, accuracy


# ══════════════════════════════════════════════════════════════
#  RECOMMENDATION ENGINE
# ══════════════════════════════════════════════════════════════
def get_recommendations(df: pd.DataFrame, genre: str, top_n: int = 6):

    genre = genre.lower().strip()

    filtered = df[
        df["genres_clean"]
        .astype(str)
        .str.lower()
        .str.contains(genre, na=False)
    ]

    filtered = filtered.sort_values(
        by="rating",
        ascending=False
    )

    return filtered.head(top_n).reset_index(drop=True)


def search_games(df: pd.DataFrame, query: str) -> pd.DataFrame:
    """
    Search games by name or genre.
    """

    q = str(query).lower().strip()

    if not q:
        return pd.DataFrame()

    # Safe lowercase conversion
    names = df["name"].astype(str).str.lower()
    genres = df["genres"].astype(str).str.lower()
    genres_clean = df["genres_clean"].astype(str).str.lower()

    # Partial matching
    mask = (
        names.str.contains(q, na=False) |
        genres.str.contains(q, na=False) |
        genres_clean.str.contains(q, na=False)
    )

    results = df[mask]

    # Sort by rating
    results = results.sort_values("rating", ascending=False)

    return results.reset_index(drop=True)



# ══════════════════════════════════════════════════════════════
#  GAME IMAGE FIXER
# ══════════════════════════════════════════════════════════════
STEAM_APP_IDS = {
    "Cyberpunk 2077": 1091500,
    "DOOM Eternal": 782330,
    "Halo Infinite": 1240440,
    "Titanfall 2": 1237970,
    "The Witcher 3: Wild Hunt": 292030,
    "Elden Ring": 1245620,
    "Red Dead Redemption 2": 1174180,
    "Grand Theft Auto V": 271590,
    "Hades": 1145360,
    "Resident Evil Village": 1196590,
    "God of War": 1593500,
    "Forza Horizon 5": 1551360,
    "EA SPORTS FC 25": 2669320,
    "Call of Duty": 1938090,
    "Minecraft": 0,
    "Valorant": 0,
    "Counter-Strike 2": 730,
    "Apex Legends": 1172470,
    "PUBG": 578080,
    "Dota 2": 570,
    "League of Legends": 0,
    "Black Myth: Wukong": 2358720,
    "Palworld": 1623730,
    "Stardew Valley": 413150,
    "Terraria": 105600,
    "Hollow Knight": 367520,
    "Sekiro": 814380,
    "Baldur's Gate 3": 1086940,
    "Starfield": 1716740,
    "Assassin's Creed Valhalla": 2208920,
}

def get_game_image(game_name, fallback_url=""):
    """
    Returns correct Steam capsule image based on real Steam App ID.
    """
    appid = STEAM_APP_IDS.get(str(game_name).strip())

    if appid and appid != 0:
        return f"https://shared.fastly.steamstatic.com/store_item_assets/steam/apps/{appid}/capsule_616x353.jpg"

    return fallback_url


# ══════════════════════════════════════════════════════════════
#  UI COMPONENTS
# ══════════════════════════════════════════════════════════════

def render_header():
    """Render the hero header with neon title."""
    st.markdown("""
    <div style="
        text-align:center;
        padding: 2.2rem 1rem 1.6rem;
        background: linear-gradient(135deg,#050a14 0%,#0d1526 100%);
        border-bottom: 1px solid rgba(0,240,255,0.15);
        margin-bottom: 1.8rem;
    ">
        <div style="font-family:'Share Tech Mono',monospace;color:#00f0ff;
                    font-size:0.8rem;letter-spacing:6px;margin-bottom:0.6rem;
                    text-transform:uppercase;">
            ◈ ML-POWERED ◈
        </div>
        <h1 style="
            font-family:'Rajdhani',sans-serif;
            font-weight:700;
            font-size:3rem;
            margin:0;
            background: linear-gradient(90deg,#00f0ff,#7c3aed,#f59e0b);
            -webkit-background-clip:text;
            -webkit-text-fill-color:transparent;
            background-clip:text;
            line-height:1.1;
        ">Genre-Based Game<br>Recommendation System</h1>
        <p style="color:#64748b;font-size:1rem;margin-top:0.8rem;
                  font-family:'Exo 2',sans-serif;letter-spacing:1px;">
            Content-Based Filtering  ·  KNN Algorithm  ·  CountVectorizer
        </p>
    </div>
    """, unsafe_allow_html=True)


def render_game_card(row: pd.Series, rank: int | None = None):
    """Render a single game recommendation card."""
    rank_badge = f"<div style='position:absolute;top:10px;left:10px;background:linear-gradient(135deg,#00f0ff,#7c3aed);color:#000;font-family:\"Rajdhani\",sans-serif;font-weight:700;font-size:0.85rem;padding:3px 10px;border-radius:20px;'>#{rank}</div>" if rank else ""

    stars = "★" * int(row["rating"]) + "☆" * (5 - int(row["rating"]))
    rating_color = "#f59e0b" if row["rating"] >= 4.5 else ("#00f0ff" if row["rating"] >= 4.0 else "#64748b")

    genre_pills = " ".join([
        f"<span style='background:rgba(124,58,237,0.25);color:#a78bfa;border:1px solid rgba(124,58,237,0.4);border-radius:20px;padding:2px 10px;font-size:0.72rem;font-family:\"Share Tech Mono\",monospace;margin-right:4px;'>{g.capitalize()}</span>"
        for g in row["genres_clean"].split()[:4]
    ])

    platform_icon = "🖥️"
    platforms_html = f"<span style='color:#64748b;font-size:0.78rem;'>{platform_icon} {row['platform']}</span>"

    st.markdown(f"""
    <div style="
        background: linear-gradient(135deg, #0d1526 0%, #111d35 100%);
        border: 1px solid rgba(0,240,255,0.12);
        border-radius: 16px;
        overflow: hidden;
        margin-bottom: 1.2rem;
        transition: all 0.3s ease;
        box-shadow: 0 4px 24px rgba(0,0,0,0.4);
        position: relative;
    ">
        {rank_badge}
        <div style="position:relative;overflow:hidden;height:180px;">
            <img src="{get_game_image(row['name'], row['image_url'])}"
                 style="width:100%;height:180px;object-fit:cover;display:block;filter:brightness(0.85);"
                 onerror="this.src='https://via.placeholder.com/616x353/0d1526/00f0ff?text=No+Image'"/>
            <div style="position:absolute;bottom:0;left:0;right:0;height:60px;
                        background:linear-gradient(transparent,#0d1526);"></div>
        </div>
        <div style="padding:1rem 1.2rem 1.2rem;">
            <h3 style="font-family:'Rajdhani',sans-serif;font-weight:700;
                       font-size:1.25rem;margin:0 0 0.35rem;color:#e2e8f0;
                       line-height:1.2;">{row['name']}</h3>
            <div style="margin-bottom:0.6rem;">{genre_pills}</div>
            <div style="display:flex;align-items:center;gap:0.6rem;margin-bottom:0.7rem;">
                <span style="color:{rating_color};font-size:1.05rem;letter-spacing:1px;">{stars}</span>
                <span style="font-family:'Share Tech Mono',monospace;color:{rating_color};
                             font-weight:700;font-size:0.95rem;">{row['rating']:.1f}</span>
            </div>
            <p style="color:#94a3b8;font-size:0.82rem;line-height:1.5;
                      margin:0 0 0.8rem;display:-webkit-box;-webkit-line-clamp:3;
                      -webkit-box-orient:vertical;overflow:hidden;">
                {row['description']}
            </p>
            <div style="border-top:1px solid rgba(0,240,255,0.08);padding-top:0.7rem;">
                <div style="font-family:'Share Tech Mono',monospace;color:#475569;
                            font-size:0.72rem;margin-bottom:0.35rem;letter-spacing:0.5px;">
                    ⚙ {row['min_requirements']}
                </div>
                {platforms_html}
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_stat_card(label: str, value, icon: str, color: str = "#00f0ff"):
    st.markdown(f"""
    <div style="
        background:linear-gradient(135deg,#0d1526,#111d35);
        border:1px solid {color}30;
        border-radius:14px;
        padding:1.2rem 1rem;
        text-align:center;
        box-shadow:0 0 16px {color}20;
    ">
        <div style="font-size:2rem;margin-bottom:0.3rem;">{icon}</div>
        <div style="font-family:'Share Tech Mono',monospace;color:{color};
                    font-size:1.8rem;font-weight:700;">{value}</div>
        <div style="color:#64748b;font-size:0.78rem;letter-spacing:1px;
                    text-transform:uppercase;margin-top:0.2rem;">{label}</div>
    </div>
    """, unsafe_allow_html=True)


def render_accuracy_badge(accuracy: float):
    pct = accuracy * 100
    color = "#22c55e" if pct >= 80 else ("#f59e0b" if pct >= 60 else "#ef4444")
    st.markdown(f"""
    <div style="
        background:linear-gradient(135deg,#0d1526,#111d35);
        border:1px solid {color}50;
        border-radius:16px;
        padding:1.5rem 2rem;
        text-align:center;
        box-shadow:0 0 24px {color}25;
        margin:1rem 0;
    ">
        <div style="font-family:'Share Tech Mono',monospace;color:#64748b;
                    font-size:0.75rem;letter-spacing:4px;text-transform:uppercase;
                    margin-bottom:0.5rem;">KNN Model Accuracy</div>
        <div style="font-family:'Rajdhani',sans-serif;font-weight:700;
                    font-size:3.5rem;color:{color};line-height:1;">
            {pct:.1f}%
        </div>
        <div style="color:#475569;font-size:0.8rem;margin-top:0.4rem;">
            Train/Test Split: 80% / 20%  ·  K = 5  ·  Metric: Euclidean
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_section_title(text: str, subtitle: str = ""):
    st.markdown(f"""
    <div style="margin:1.6rem 0 1rem;">
        <h2 style="font-family:'Rajdhani',sans-serif;font-weight:700;
                   font-size:1.6rem;margin:0;color:#e2e8f0;
                   border-left:3px solid #00f0ff;padding-left:0.75rem;">
            {text}
        </h2>
        {f'<p style="color:#64748b;font-size:0.85rem;margin:0.25rem 0 0 calc(0.75rem + 3px);">{subtitle}</p>' if subtitle else ''}
    </div>
    """, unsafe_allow_html=True)


def render_footer():
    st.markdown("""
    <div style="
        margin-top:4rem;
        padding:1.5rem;
        border-top:1px solid rgba(0,240,255,0.1);
        text-align:center;
        color:#334155;
        font-size:0.8rem;
        font-family:'Share Tech Mono',monospace;
        letter-spacing:1px;
    ">
        GENRE-BASED GAME RECOMMENDATION SYSTEM  ·  PYTHON + STREAMLIT + SCIKIT-LEARN
        <br>Content-Based Filtering via K-Nearest Neighbors (KNN) Algorithm
        <br><span style="color:#1e293b;">★</span>
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════
def render_sidebar(df: pd.DataFrame, accuracy: float):
    with st.sidebar:
        # Logo / Title
        st.markdown("""
        <div style="text-align:center;padding:1rem 0 1.5rem;">
            <div style="font-size:2.5rem;">🎮</div>
            <div style="font-family:'Rajdhani',sans-serif;font-weight:700;
                        font-size:1.2rem;color:#00f0ff;letter-spacing:2px;">
                GAME REC
            </div>
            <div style="color:#475569;font-size:0.72rem;letter-spacing:1px;">
                ML-POWERED ENGINE
            </div>
        </div>
        <hr style="border-color:rgba(0,240,255,0.1);margin-bottom:1.5rem;"/>
        """, unsafe_allow_html=True)

        # Navigation
        page = st.radio(
            "NAVIGATE",
            ["🎯  Recommendations", "🔍  Search Games", "📊  Model Info", "🏆  Top Rated"],
            label_visibility="visible",
        )

        st.markdown("<hr style='border-color:rgba(0,240,255,0.1);margin:1.2rem 0;'/>", unsafe_allow_html=True)

        # Quick Stats
        st.markdown("""
        <div style="color:#64748b;font-size:0.72rem;letter-spacing:2px;
                    text-transform:uppercase;margin-bottom:0.8rem;">
            Dataset Stats
        </div>
        """, unsafe_allow_html=True)

        all_genres = set()
        for g in df["genres_clean"]:
            all_genres.update(g.split())

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Games", len(df))
        with col2:
            st.metric("Genres", len(all_genres))

        st.metric("Avg Rating", f"{df['rating'].mean():.2f} ⭐")
        st.metric("Model Accuracy", f"{accuracy*100:.1f}%")

        st.markdown("<hr style='border-color:rgba(0,240,255,0.1);margin:1.2rem 0;'/>", unsafe_allow_html=True)
        st.markdown("""
        <div style="color:#334155;font-size:0.7rem;text-align:center;line-height:1.6;">
            Algorithm: K-Nearest Neighbors<br>
            Features: CountVectorizer<br>
            Split: 80% Train / 20% Test
        </div>
        """, unsafe_allow_html=True)

    return page.split("  ")[-1].strip()  # return clean page name


# ══════════════════════════════════════════════════════════════
#  PAGE: RECOMMENDATIONS
# ══════════════════════════════════════════════════════════════
def page_recommendations(df: pd.DataFrame):
    render_section_title("🎯 Game Recommendations", "Select a genre to discover your next favourite game")

    # Collect all unique genre tokens
    all_genres: list[str] = sorted(set(
        token.capitalize()
        for genres_str in df["genres_clean"]
        for token in genres_str.split()
    ))

    col_sel, col_num, col_btn = st.columns([3, 1.5, 1.5])
    with col_sel:
        selected_genre = st.selectbox("Select Genre", all_genres, label_visibility="visible")
    with col_num:
        top_n = st.selectbox("Results", [4, 6, 8, 10], index=1, label_visibility="visible")
    with col_btn:
        st.markdown("<br/>", unsafe_allow_html=True)
        search_clicked = st.button("🚀 Get Recommendations", use_container_width=True)

    if search_clicked:
        with st.spinner("🤖 Running KNN engine…"):
            time.sleep(0.6)            # brief UX pause for the spinner
            results = get_recommendations(df, selected_genre, top_n)

        if results.empty:
            st.warning(f"No games found for genre **{selected_genre}**. Try another genre.")
            return

        st.success(f"✅ Found **{len(results)}** games matching **{selected_genre}** — sorted by rating")

        # Render cards in 2-column grid
        cols = st.columns(2)
        for i, (_, row) in enumerate(results.iterrows()):
            with cols[i % 2]:
                render_game_card(row, rank=i + 1)
    else:
        # Placeholder
        st.markdown("""
        <div style="
            text-align:center;padding:3rem 1rem;
            border:1px dashed rgba(0,240,255,0.15);
            border-radius:16px;color:#334155;
        ">
            <div style="font-size:3rem;margin-bottom:0.8rem;">🎮</div>
            <div style="font-family:'Rajdhani',sans-serif;font-size:1.2rem;color:#475569;">
                Select a genre and click <span style="color:#00f0ff;">Get Recommendations</span>
            </div>
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  PAGE: SEARCH
# ══════════════════════════════════════════════════════════════
def page_search(df: pd.DataFrame):
    render_section_title("🔍 Search Games", "Search by game name or genre keyword")

    query = st.text_input("Search…", placeholder="e.g. RPG, Cyberpunk, Horror…")

    if query:
        with st.spinner("Searching…"):
            results = search_games(df, query)

        if results.empty:
            st.warning(f"No results found for **{query}**.")
            return

        st.success(f"✅ **{len(results)}** result(s) for '{query}'")
        cols = st.columns(2)
        for i, (_, row) in enumerate(results.iterrows()):
            with cols[i % 2]:
                render_game_card(row)


# ══════════════════════════════════════════════════════════════
#  PAGE: MODEL INFO
# ══════════════════════════════════════════════════════════════
def page_model_info(df: pd.DataFrame, accuracy: float):
    render_section_title("📊 ML Model Information", "KNN classifier training details and dataset overview")

    # Accuracy badge
    render_accuracy_badge(accuracy)

    st.markdown("<br/>", unsafe_allow_html=True)

    # Dataset overview
    render_section_title("Dataset Overview")
    all_genres = set(t for g in df["genres_clean"] for t in g.split())

    c1, c2, c3, c4 = st.columns(4)
    with c1: render_stat_card("Total Games",   len(df),              "🎮", "#00f0ff")
    with c2: render_stat_card("Unique Genres",  len(all_genres),     "🏷️", "#7c3aed")
    with c3: render_stat_card("Avg Rating",     f"{df['rating'].mean():.2f}", "⭐", "#f59e0b")
    with c4: render_stat_card("Model Accuracy", f"{accuracy*100:.0f}%",       "🤖", "#22c55e")

    st.markdown("<br/>", unsafe_allow_html=True)

    # Pipeline explanation
    render_section_title("ML Pipeline")
    steps = [
        ("1️⃣", "Data Loading",      "30 manually curated games across 10+ genres"),
        ("2️⃣", "Null Removal",      "dropna() removes any rows with missing values"),
        ("3️⃣", "Duplicate Removal", "drop_duplicates() on game name column"),
        ("4️⃣", "Genre Cleaning",    "Lowercase, strip whitespace, remove special characters"),
        ("5️⃣", "CountVectorizer",   "Converts genre text into numeric feature matrix"),
        ("6️⃣", "LabelEncoder",      "Encodes primary genre as integer class labels"),
        ("7️⃣", "Train/Test Split",  "80% training data, 20% testing data (random_state=42)"),
        ("8️⃣", "KNN Classifier",    "K=5, Euclidean distance metric, fitted on train set"),
        ("9️⃣", "Accuracy Score",    "accuracy_score(y_test, y_pred) on the test split"),
    ]
    for icon, title, desc in steps:
        st.markdown(f"""
        <div style="display:flex;gap:1rem;align-items:flex-start;
                    background:rgba(13,21,38,0.6);border-radius:10px;
                    padding:0.8rem 1rem;margin-bottom:0.5rem;
                    border:1px solid rgba(0,240,255,0.08);">
            <span style="font-size:1.3rem;">{icon}</span>
            <div>
                <div style="font-family:'Rajdhani',sans-serif;font-weight:700;
                            color:#e2e8f0;font-size:1rem;">{title}</div>
                <div style="color:#64748b;font-size:0.82rem;">{desc}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br/>", unsafe_allow_html=True)

    # Raw dataset preview
    render_section_title("Raw Dataset Preview")
    preview = df[["name", "genres", "rating", "primary_genre"]].copy()
    st.dataframe(
        preview.style.background_gradient(subset=["rating"], cmap="Blues"),
        use_container_width=True,
        height=300,
    )


# ══════════════════════════════════════════════════════════════
#  PAGE: TOP RATED
# ══════════════════════════════════════════════════════════════
def page_top_rated(df: pd.DataFrame):
    render_section_title("🏆 Top Rated Games", "The highest-rated games in our database")

    top = df.sort_values("rating", ascending=False).head(8).reset_index(drop=True)

    cols = st.columns(2)
    for i, (_, row) in enumerate(top.iterrows()):
        with cols[i % 2]:
            render_game_card(row, rank=i + 1)


# ══════════════════════════════════════════════════════════════
#  MAIN APPLICATION ENTRY POINT
# ══════════════════════════════════════════════════════════════
def main():
    # 1. Load & preprocess data
    raw_df  = load_dataset()
    df      = preprocess_data(raw_df)

    # 2. Train ML model
    vectorizer, knn, le, accuracy = train_model(df)

    # 3. Render header
    render_header()

    # 4. Render sidebar and get active page
    active_page = render_sidebar(df, accuracy)

    # 5. Route to the correct page
    if active_page == "Recommendations":
        page_recommendations(df)
    elif active_page == "Search Games":
        page_search(df)
    elif active_page == "Model Info":
        page_model_info(df, accuracy)
    elif active_page == "Top Rated":
        page_top_rated(df)

    # 6. Footer
    render_footer()


# ── Run ───────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
