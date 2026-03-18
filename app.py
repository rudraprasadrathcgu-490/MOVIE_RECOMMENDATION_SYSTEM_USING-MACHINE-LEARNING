"""
app.py  –  CineMatch  |  Netflix-inspired UI
Run:  streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split

from data_loader import (
    load_ratings, load_movies, load_users,
    build_user_item_matrix, get_movie_stats,
)
from recommender import HybridRecommender

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CineMatch",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Master CSS  ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Barlow:ital,wght@0,300;0,400;0,600;0,700;1,300&display=swap');

*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

html, body, [data-testid="stAppViewContainer"],
[data-testid="stApp"] {
    background: #141414 !important;
    color: #e5e5e5 !important;
    font-family: 'Barlow', sans-serif !important;
}

[data-testid="stSidebar"] { display: none !important; }
[data-testid="stHeader"]  { background: transparent !important; }
.block-container { padding: 0 !important; max-width: 100% !important; }
section[data-testid="stMainBlockContainer"] { padding: 0 !important; }
#MainMenu, footer, [data-testid="stToolbar"] { visibility: hidden; }

.nf-navbar {
    position: sticky; top: 0; z-index: 9999;
    display: flex; align-items: center; justify-content: space-between;
    padding: 0 4%;
    height: 68px;
    background: linear-gradient(to bottom, #000 0%, rgba(20,20,20,.92) 70%, transparent 100%);
    backdrop-filter: blur(6px);
    border-bottom: 1px solid rgba(255,255,255,.06);
}
.nf-logo {
    font-family: 'Bebas Neue', sans-serif;
    font-size: 2.2rem; letter-spacing: 2px;
    color: #E50914;
    text-shadow: 0 0 30px rgba(229,9,20,.5);
    user-select: none;
}
.nf-logo span { color: #fff; }
.nf-badge {
    background: #E50914; color: #fff;
    font-size: .7rem; font-weight: 700; letter-spacing: 1px;
    padding: 3px 10px; border-radius: 3px; text-transform: uppercase;
}

.nf-hero {
    position: relative; width: 100%; min-height: 520px;
    display: flex; align-items: flex-end;
    padding: 0 4% 3%;
    background:
        linear-gradient(to right,  rgba(20,20,20,.95) 30%, transparent 70%),
        linear-gradient(to top,    rgba(20,20,20,1)   0%,  transparent 40%),
        linear-gradient(135deg, #1a0000 0%, #2d0505 30%, #0d0d0d 60%, #141414 100%);
    overflow: hidden;
    margin-bottom: 2rem;
}
.nf-hero::before {
    content: '';
    position: absolute; inset: 0;
    background: radial-gradient(ellipse 60% 80% at 70% 40%, rgba(229,9,20,.12) 0%, transparent 70%);
    pointer-events: none;
}
.nf-hero-content { position: relative; z-index: 2; max-width: 500px; }
.nf-hero-eyebrow {
    font-size: .75rem; font-weight: 700; letter-spacing: 3px;
    text-transform: uppercase; color: #E50914; margin-bottom: .6rem;
}
.nf-hero-title {
    font-family: 'Bebas Neue', sans-serif;
    font-size: clamp(3rem, 6vw, 5rem);
    line-height: 1; letter-spacing: 2px;
    color: #fff;
    text-shadow: 2px 4px 24px rgba(0,0,0,.8);
    margin-bottom: .8rem;
}
.nf-hero-title em { color: #E50914; font-style: normal; }
.nf-hero-sub {
    font-size: 1rem; font-weight: 300; color: #b3b3b3; line-height: 1.6;
    margin-bottom: 1.6rem;
}
.nf-hero-stats { display: flex; gap: 2rem; margin-bottom: 1.8rem; }
.nf-hero-stat .v {
    font-family: 'Bebas Neue', sans-serif; font-size: 2.2rem;
    color: #E50914; line-height: 1;
}
.nf-hero-stat .l { font-size: .7rem; letter-spacing: 1.5px; color: #888; text-transform: uppercase; }

.nf-section { padding: 0 4% 2.5rem; }
.nf-section-header {
    display: flex; align-items: center; justify-content: space-between;
    margin-bottom: 1rem;
}
.nf-section-title {
    font-family: 'Bebas Neue', sans-serif;
    font-size: 1.4rem; letter-spacing: 1.5px; color: #fff;
}

.nf-row {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(160px, 1fr));
    gap: 6px;
}
.nf-card {
    position: relative; border-radius: 6px; overflow: hidden;
    background: #2a2a2a; aspect-ratio: 2/3;
    cursor: pointer;
    transition: transform .25s ease, box-shadow .25s ease;
}
.nf-card:hover {
    transform: scale(1.08) translateY(-4px);
    box-shadow: 0 20px 60px rgba(0,0,0,.8), 0 0 0 2px rgba(229,9,20,.4);
    z-index: 10;
}
.nf-card-poster {
    width: 100%; height: 100%;
    display: flex; flex-direction: column;
    align-items: center; justify-content: center;
    padding: 1rem;
    background: linear-gradient(160deg, #1a1a1a 0%, #0d0d0d 100%);
}
.nf-card-rank {
    position: absolute; top: 8px; left: 10px;
    font-family: 'Bebas Neue', sans-serif; font-size: 3rem;
    color: rgba(255,255,255,.12); line-height: 1;
}
.nf-card-badge {
    position: absolute; top: 8px; right: 8px;
    background: #E50914; color: #fff;
    font-size: .6rem; font-weight: 700; letter-spacing: .8px;
    padding: 2px 6px; border-radius: 3px; text-transform: uppercase;
}
.nf-card-icon { font-size: 2.5rem; margin-bottom: .5rem; opacity: .6; }
.nf-card-title {
    font-size: .75rem; font-weight: 600; color: #e5e5e5;
    text-align: center; line-height: 1.3;
}
.nf-card-genres {
    font-size: .6rem; color: #888; text-align: center;
    margin-top: 4px; line-height: 1.4;
}
.nf-card-overlay {
    position: absolute; inset: 0;
    background: linear-gradient(to top, rgba(0,0,0,.95) 0%, rgba(0,0,0,.3) 50%, transparent 100%);
    display: flex; flex-direction: column; justify-content: flex-end;
    padding: .7rem;
    opacity: 0; transition: opacity .25s;
}
.nf-card:hover .nf-card-overlay { opacity: 1; }
.nf-card-overlay-title { font-size: .75rem; font-weight: 700; color: #fff; line-height: 1.3; }
.nf-card-overlay-score { font-size: .65rem; color: #E50914; font-weight: 700; margin-top: 3px; }
.nf-card-play {
    display: inline-flex; align-items: center; justify-content: center;
    width: 28px; height: 28px; border-radius: 50%;
    background: #fff; color: #000; font-size: .75rem;
    margin-top: 6px;
}

.nf-input-panel {
    background: linear-gradient(135deg, #1a1a1a 0%, #111 100%);
    border: 1px solid rgba(255,255,255,.08);
    border-radius: 10px;
    padding: 2rem;
    margin: 0 4% 2rem;
}
.nf-input-panel h3 {
    font-family: 'Bebas Neue', sans-serif;
    font-size: 1.3rem; letter-spacing: 1.5px; color: #fff;
    margin-bottom: 1.2rem;
}

div[data-testid="stNumberInput"] input,
div[data-testid="stSelectbox"] > div > div,
div[data-testid="stMultiSelect"] > div > div {
    background: #2a2a2a !important;
    border: 1px solid rgba(255,255,255,.12) !important;
    color: #fff !important;
    border-radius: 6px !important;
}
div[data-testid="stButton"] button {
    background: #E50914 !important; color: #fff !important;
    font-family: 'Barlow', sans-serif !important;
    font-weight: 700 !important; letter-spacing: 1px !important;
    border: none !important; border-radius: 4px !important;
    padding: 0.6rem 2rem !important;
    box-shadow: 0 4px 20px rgba(229,9,20,.3) !important;
    transition: all .2s !important;
}
div[data-testid="stButton"] button:hover {
    background: #ff1a27 !important;
    box-shadow: 0 6px 30px rgba(229,9,20,.5) !important;
    transform: translateY(-1px) !important;
}
div[data-testid="stTabs"] [role="tab"] {
    color: #b3b3b3 !important; font-family: 'Barlow', sans-serif !important;
    font-weight: 600 !important; letter-spacing: .8px !important;
}
div[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
    color: #fff !important; border-bottom: 2px solid #E50914 !important;
}
[data-testid="metric-container"] {
    background: #1a1a1a !important;
    border: 1px solid rgba(255,255,255,.08) !important;
    border-radius: 8px !important; padding: 1rem !important;
}
[data-testid="metric-container"] [data-testid="stMetricValue"] {
    color: #E50914 !important;
    font-family: 'Bebas Neue', sans-serif !important;
    font-size: 2rem !important;
}
.nf-divider {
    width: 100%; height: 1px;
    background: linear-gradient(to right, transparent, rgba(229,9,20,.3), transparent);
    margin: 1.5rem 0;
}
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #141414; }
::-webkit-scrollbar-thumb { background: #333; border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: #E50914; }
</style>
""", unsafe_allow_html=True)


# ── Data & model ──────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading dataset…")
def load_all_data():
    ratings = load_ratings()
    movies  = load_movies()
    users   = load_users()
    stats   = get_movie_stats(ratings, movies)
    return ratings, movies, users, stats


@st.cache_resource(show_spinner="Training models…")
def train_model(_key):
    ratings, movies, _, _ = load_all_data()
    matrix = build_user_item_matrix(ratings)
    model  = HybridRecommender(cf_weight=0.6, cb_weight=0.4)
    model.fit(matrix, movies)
    _, test = train_test_split(ratings, test_size=0.2, random_state=42)
    metrics = model.evaluate(test)
    return model, metrics


ratings, movies, users, stats = load_all_data()
model, metrics = train_model(len(ratings))

GENRE_ICONS = {
    "Action": "💥", "Adventure": "🗺️", "Animation": "🎨",
    "Comedy": "😂", "Crime": "🔫", "Drama": "🎭",
    "Fantasy": "🧙", "Horror": "👻", "Musical": "🎵",
    "Romance": "❤️", "Sci-Fi": "🚀", "Thriller": "🔪",
    "War": "⚔️", "Western": "🤠", "Documentary": "📽️",
    "Mystery": "🕵️", "Children": "🧒", "Film-Noir": "🎩",
}

def get_icon(genres_str):
    for g, icon in GENRE_ICONS.items():
        if g in str(genres_str):
            return icon
    return "🎬"

def dark_layout():
    return dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#b3b3b3", family="Barlow"),
        margin=dict(l=10, r=10, t=40, b=10),
    )

def movie_cards_html(df, score_col=None, show_rank=True):
    html = '<div class="nf-row">'
    for i, (_, row) in enumerate(df.iterrows()):
        icon  = get_icon(row.get("genres", ""))
        short = row["title"][:28] + "…" if len(row["title"]) > 28 else row["title"]
        genre_s = " · ".join(str(row.get("genres","")).split("|")[:2])
        badge = f"#{i+1}" if show_rank else ""
        overlay_score = ""
        if score_col and score_col in row:
            s = float(row[score_col])
            overlay_score = f"Score: {s:.2f}" if s <= 1 else f"{s:.1f} ⭐"
        html += f"""
        <div class="nf-card">
            <div class="nf-card-poster">
                {"<div class='nf-card-rank'>" + f"{i+1:02d}" + "</div>" if show_rank else ""}
                <div class="nf-card-icon">{icon}</div>
                <div class="nf-card-title">{short}</div>
                <div class="nf-card-genres">{genre_s}</div>
            </div>
            <div class="nf-card-badge">{badge}</div>
            <div class="nf-card-overlay">
                <div class="nf-card-overlay-title">{short}</div>
                <div class="nf-card-overlay-score">{overlay_score}</div>
                <span class="nf-card-play">▶</span>
            </div>
        </div>"""
    html += "</div>"
    return html


# ── Navbar ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="nf-navbar">
    <div class="nf-logo">CINE<span>MATCH</span></div>
    <div><span class="nf-badge">AI Powered</span></div>
</div>
""", unsafe_allow_html=True)

# ── Navigation tabs ───────────────────────────────────────────────────────────
PAGES = ["🏠 Discover", "🎯 Recommend", "🔍 Similarity", "📊 Analytics", "⚙️ Model"]
if "page" not in st.session_state:
    st.session_state.page = "🏠 Discover"

nav_cols = st.columns(len(PAGES))
for col, pg in zip(nav_cols, PAGES):
    with col:
        if st.button(pg, key=f"nav_{pg}", use_container_width=True):
            st.session_state.page = pg
            st.rerun()

st.markdown('<div class="nf-divider"></div>', unsafe_allow_html=True)
page = st.session_state.page


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1 – DISCOVER
# ═══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Discover":
    total_users   = ratings["user_id"].nunique()
    total_movies  = ratings["movie_id"].nunique()
    total_ratings = len(ratings)

    st.markdown(f"""
    <div class="nf-hero">
      <div class="nf-hero-content">
        <div class="nf-hero-eyebrow">✦ AI-Powered Recommendations</div>
        <div class="nf-hero-title">YOUR NEXT<br><em>FAVOURITE</em><br>MOVIE AWAITS</div>
        <div class="nf-hero-sub">
          Hybrid ML engine combining collaborative filtering &amp; content-based AI
          to surface exactly what you'll love — before you know it yourself.
        </div>
        <div class="nf-hero-stats">
          <div class="nf-hero-stat"><div class="v">{total_users:,}</div><div class="l">Users</div></div>
          <div class="nf-hero-stat"><div class="v">{total_movies:,}</div><div class="l">Movies</div></div>
          <div class="nf-hero-stat"><div class="v">{total_ratings//1000}K</div><div class="l">Ratings</div></div>
          <div class="nf-hero-stat"><div class="v">{metrics["MAE"]}</div><div class="l">MAE Score</div></div>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Top-rated row
    top_movies = (
        stats[stats["num_ratings"] >= 80]
        .sort_values("avg_rating", ascending=False).head(12)
    )
    st.markdown('<div class="nf-section">', unsafe_allow_html=True)
    st.markdown('<div class="nf-section-header"><div class="nf-section-title">🔥 Top Rated</div></div>', unsafe_allow_html=True)

    cards = '<div class="nf-row">'
    for i, (_, row) in enumerate(top_movies.iterrows()):
        icon  = get_icon(row["genres"])
        short = row["title"][:28] + "…" if len(row["title"]) > 28 else row["title"]
        genre_s = " · ".join(str(row["genres"]).split("|")[:2])
        cards += f"""
        <div class="nf-card">
          <div class="nf-card-poster">
            <div class="nf-card-rank">{i+1:02d}</div>
            <div class="nf-card-icon">{icon}</div>
            <div class="nf-card-title">{short}</div>
            <div class="nf-card-genres">{genre_s}</div>
          </div>
          <div class="nf-card-badge">★ {row['avg_rating']:.1f}</div>
          <div class="nf-card-overlay">
            <div class="nf-card-overlay-title">{short}</div>
            <div class="nf-card-overlay-score">⭐ {row['avg_rating']:.2f} · {int(row['num_ratings'])} reviews</div>
            <span class="nf-card-play">▶</span>
          </div>
        </div>"""
    cards += "</div>"
    st.markdown(cards, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    # Most reviewed row
    pop = stats.sort_values("num_ratings", ascending=False).head(12)
    st.markdown('<div class="nf-section">', unsafe_allow_html=True)
    st.markdown('<div class="nf-section-header"><div class="nf-section-title">👥 Most Reviewed</div></div>', unsafe_allow_html=True)
    cards2 = '<div class="nf-row">'
    for _, row in pop.iterrows():
        icon  = get_icon(row["genres"])
        short = row["title"][:28] + "…" if len(row["title"]) > 28 else row["title"]
        genre_s = " · ".join(str(row["genres"]).split("|")[:2])
        cards2 += f"""
        <div class="nf-card">
          <div class="nf-card-poster">
            <div class="nf-card-icon">{icon}</div>
            <div class="nf-card-title">{short}</div>
            <div class="nf-card-genres">{genre_s}</div>
          </div>
          <div class="nf-card-badge">{int(row['num_ratings'])}★</div>
          <div class="nf-card-overlay">
            <div class="nf-card-overlay-title">{short}</div>
            <div class="nf-card-overlay-score">{int(row['num_ratings'])} ratings · ⭐ {row['avg_rating']:.2f}</div>
            <span class="nf-card-play">▶</span>
          </div>
        </div>"""
    cards2 += "</div>"
    st.markdown(cards2, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2 – RECOMMEND
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🎯 Recommend":
    st.markdown("""
    <div style="padding:2.5rem 4% 1rem;">
      <div style="font-family:'Bebas Neue',sans-serif;font-size:2.5rem;letter-spacing:2px;color:#fff;">
        YOUR PERSONAL <em style="color:#E50914;">WATCHLIST</em>
      </div>
      <div style="color:#888;font-size:.95rem;margin-top:.3rem;">
        Enter your User ID and let AI curate your next binge
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="nf-input-panel"><h3>⚙️ RECOMMENDATION SETTINGS</h3>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns([1,1,1])
    with c1:
        user_id = st.number_input("User ID", min_value=1, max_value=int(ratings["user_id"].max()), value=1, step=1)
    with c2:
        top_n = st.slider("Results", 5, 20, 10)
    with c3:
        method = st.selectbox("Algorithm", ["🔀 Hybrid (CF + CB)", "👥 Collaborative Filtering", "🎭 Content-Based"])
    genres_filter = st.multiselect(
        "🎭 Filter by genre",
        options=sorted({g for gs in movies["genres"].str.split("|") for g in gs if g}),
    )
    run = st.button("▶  GET MY RECOMMENDATIONS")
    st.markdown("</div>", unsafe_allow_html=True)

    if run:
        with st.spinner("🍿 Crunching the matrix…"):
            if "Hybrid" in method:
                recs = model.recommend(user_id, movies, ratings, top_n=top_n)
            elif "Collaborative" in method:
                recs = model.cf.recommend(user_id, movies, ratings, top_n=top_n)
            else:
                recs = model.cb.recommend_for_user(user_id, ratings, top_n=top_n)

        if recs.empty:
            st.warning("No recommendations found for this user.")
        else:
            if genres_filter:
                recs = recs[recs["genres"].apply(lambda g: any(gf in g for gf in genres_filter))]

            st.markdown(f"""
            <div style="padding:0 4% 1rem;">
              <div class="nf-section-header">
                <div class="nf-section-title">🎬 Picks for User {user_id}</div>
                <div style="color:#888;font-size:.8rem;">{len(recs)} titles</div>
              </div>
            </div>
            """, unsafe_allow_html=True)

            score_col = (
                "hybrid_score" if "hybrid_score" in recs.columns else
                "predicted_rating" if "predicted_rating" in recs.columns else
                "content_score"
            )
            st.markdown(
                '<div style="padding:0 4%">' + movie_cards_html(recs, score_col=score_col) + "</div>",
                unsafe_allow_html=True,
            )

            st.markdown('<div class="nf-divider" style="margin:2rem 4%;width:92%"></div>', unsafe_allow_html=True)
            st.markdown(f'<div style="padding:0 4% .5rem;"><div class="nf-section-title">📋 HISTORY – USER {user_id}</div></div>', unsafe_allow_html=True)

            hist = (
                ratings[ratings["user_id"] == user_id]
                .merge(movies[["movie_id","title","genres"]], on="movie_id")
                .sort_values("rating", ascending=False).head(15)
            )
            if not hist.empty:
                fig = go.Figure(go.Bar(
                    x=hist["title"], y=hist["rating"],
                    marker=dict(
                        color=hist["rating"],
                        colorscale=[[0,"#1a1a1a"],[0.4,"#8B0000"],[1,"#E50914"]],
                        line=dict(width=0),
                    ),
                ))
                fig.update_layout(**dark_layout(), height=280, xaxis_tickangle=-40, yaxis=dict(range=[0,5.5]))
                st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 3 – SIMILARITY
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Similarity":
    st.markdown("""
    <div style="padding:2.5rem 4% 1rem;">
      <div style="font-family:'Bebas Neue',sans-serif;font-size:2.5rem;letter-spacing:2px;color:#fff;">
        FIND <em style="color:#E50914;">SIMILAR</em> MOVIES
      </div>
      <div style="color:#888;font-size:.95rem;margin-top:.3rem;">Content-based AI similarity using TF-IDF genre vectors</div>
    </div>
    """, unsafe_allow_html=True)

    ca, cb = st.columns([2,1])
    with ca:
        chosen = st.selectbox("🎬 Select a movie", movies.sort_values("title")["title"].tolist())
    with cb:
        n_sim = st.slider("Results", 5, 20, 10)

    if st.button("🔎 FIND SIMILAR MOVIES"):
        row = movies[movies["title"] == chosen].iloc[0]
        sims = model.cb.similar_movies(int(row["movie_id"]), top_n=n_sim)
        if sims.empty:
            st.warning("No similar movies found.")
        else:
            st.markdown(f"""
            <div style="padding:.5rem 4% 1.5rem;">
              <div style="font-size:1rem;color:#b3b3b3;">
                Because you liked &nbsp;<strong style="color:#fff;">{get_icon(row['genres'])} {chosen}</strong>
              </div>
            </div>""", unsafe_allow_html=True)

            sims["similarity_score"] = sims["similarity_score"].round(3)
            fig = go.Figure(go.Bar(
                x=sims["similarity_score"], y=sims["title"],
                orientation="h",
                marker=dict(color=sims["similarity_score"], colorscale=[[0,"#2a0000"],[1,"#E50914"]], line=dict(width=0)),
                text=sims["similarity_score"].round(2), textposition="outside",
                textfont=dict(color="#b3b3b3", size=11),
            ))
            fig.update_layout(**dark_layout(), height=max(350, n_sim*36),
                              yaxis=dict(categoryorder="total ascending"), xaxis=dict(range=[0,1.1]))
            st.plotly_chart(fig, use_container_width=True)

            st.markdown(
                '<div style="padding:0 4%">' + movie_cards_html(sims, score_col="similarity_score", show_rank=False) + "</div>",
                unsafe_allow_html=True,
            )


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 4 – ANALYTICS
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Analytics":
    st.markdown("""
    <div style="padding:2.5rem 4% 1rem;">
      <div style="font-family:'Bebas Neue',sans-serif;font-size:2.5rem;letter-spacing:2px;color:#fff;">
        DATA <em style="color:#E50914;">ANALYTICS</em>
      </div>
    </div>""", unsafe_allow_html=True)

    k1,k2,k3,k4 = st.columns(4)
    for col,val,lbl in [
        (k1, f"{ratings['user_id'].nunique():,}", "Total Users"),
        (k2, f"{ratings['movie_id'].nunique():,}", "Total Movies"),
        (k3, f"{len(ratings):,}", "Total Ratings"),
        (k4, f"{ratings['rating'].mean():.2f} ⭐", "Avg Rating"),
    ]:
        col.metric(lbl, val)

    st.markdown('<div class="nf-divider"></div>', unsafe_allow_html=True)
    tab1, tab2, tab3 = st.tabs(["  Rating Distribution  ","  Top Movies  ","  Genre Breakdown  "])

    with tab1:
        c1,c2 = st.columns(2)
        with c1:
            fig = px.histogram(ratings, x="rating", nbins=9, color_discrete_sequence=["#E50914"], title="Rating Distribution")
            fig.update_layout(**dark_layout(), height=320)
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            ua = ratings.groupby("user_id").size().reset_index(name="count").sort_values("count",ascending=False).head(20)
            fig2 = px.bar(ua, x="user_id", y="count", color="count",
                          color_continuous_scale=[[0,"#2a0000"],[1,"#E50914"]], title="Top 20 Active Users")
            fig2.update_layout(**dark_layout(), height=320)
            st.plotly_chart(fig2, use_container_width=True)

    with tab2:
        min_v = st.slider("Min ratings", 10, 200, 50)
        top20 = stats[stats["num_ratings"]>=min_v].sort_values("avg_rating",ascending=False).head(20)
        fig = go.Figure(go.Bar(
            x=top20["avg_rating"], y=top20["title"], orientation="h",
            marker=dict(color=top20["avg_rating"], colorscale=[[0,"#2a0000"],[1,"#E50914"]], line=dict(width=0)),
        ))
        fig.update_layout(**dark_layout(), height=560, title=f"Top 20 Movies (≥{min_v} ratings)",
                          yaxis=dict(categoryorder="total ascending"))
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        GENRES = ["Action","Adventure","Animation","Children","Comedy","Crime",
                  "Documentary","Drama","Fantasy","Film-Noir","Horror","Musical",
                  "Mystery","Romance","Sci-Fi","Thriller","War","Western"]
        gdf = pd.DataFrame({"Genre":GENRES,"Count":[movies["genres"].str.contains(g).sum() for g in GENRES]}).sort_values("Count",ascending=False)
        c1,c2 = st.columns(2)
        with c1:
            fig = px.pie(gdf, names="Genre", values="Count",
                         color_discrete_sequence=px.colors.sequential.Reds_r, title="Movies by Genre", hole=0.4)
            fig.update_layout(**dark_layout(), height=400)
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            fig2 = px.bar(gdf.head(10), x="Count", y="Genre", orientation="h",
                          color="Count", color_continuous_scale=[[0,"#2a0000"],[1,"#E50914"]], title="Top 10 Genres")
            fig2.update_layout(**dark_layout(), height=400, yaxis=dict(categoryorder="total ascending"))
            st.plotly_chart(fig2, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 5 – MODEL
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "⚙️ Model":
    st.markdown("""
    <div style="padding:2.5rem 4% 1rem;">
      <div style="font-family:'Bebas Neue',sans-serif;font-size:2.5rem;letter-spacing:2px;color:#fff;">
        MODEL <em style="color:#E50914;">PERFORMANCE</em>
      </div>
    </div>""", unsafe_allow_html=True)

    m1,m2,m3,m4 = st.columns(4)
    m1.metric("MAE",  metrics["MAE"])
    m2.metric("RMSE", metrics["RMSE"])
    m3.metric("SVD Components", "50")
    m4.metric("Train / Test Split", "80 / 20 %")

    st.markdown('<div class="nf-divider"></div>', unsafe_allow_html=True)
    c1,c2 = st.columns([3,2])

    with c1:
        st.markdown('<div class="nf-section-title" style="margin-bottom:1rem">📐 Architecture</div>', unsafe_allow_html=True)
        st.markdown("""
| Component | Method | Library |
|---|---|---|
| **Collaborative Filtering** | Truncated SVD | scikit-learn |
| **Content-Based** | TF-IDF + Cosine Similarity | scikit-learn |
| **Hybrid Blend** | Weighted Score Fusion (60/40) | NumPy/Pandas |
| **Dataset** | MovieLens 100K | GroupLens |
        """)
        explained = model.cf.svd.explained_variance_ratio_
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=list(range(1,len(explained)+1)), y=np.cumsum(explained)*100,
            mode="lines", fill="tozeroy",
            fillcolor="rgba(229,9,20,.15)",
            line=dict(color="#E50914", width=2),
        ))
        fig.update_layout(**dark_layout(), height=300, title="SVD Cumulative Explained Variance",
                          xaxis_title="Components", yaxis_title="Variance (%)")
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.markdown('<div class="nf-section-title" style="margin-bottom:1rem">🏗️ How It Works</div>', unsafe_allow_html=True)
        st.markdown("""
**1. Collaborative Filtering**
Decomposes the User × Movie matrix via SVD to discover hidden taste patterns.

**2. Content-Based Filtering**
TF-IDF genre vectors + cosine similarity to find movies like what you loved.

**3. Hybrid Blend**
```
score = 0.6 × CF_score + 0.4 × CB_score
```
Balances personalisation with discoverability.
        """)