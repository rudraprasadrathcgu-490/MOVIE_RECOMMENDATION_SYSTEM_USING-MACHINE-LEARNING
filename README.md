# 🎬 CineMatch — ML Movie Recommendation System

A production-ready movie recommendation system built with **Python**, using the **MovieLens 100K** dataset.

## 🚀 Features

| Feature | Details |
|---|---|
| Collaborative Filtering | SVD matrix factorisation (scikit-learn) |
| Content-Based Filtering | TF-IDF genre similarity |
| Hybrid Recommender | Weighted blend of both (60% CF + 40% CB) |
| Rating Prediction | Predicts any user–movie rating |
| Interactive UI | Multi-page Streamlit dashboard |
| Analytics | Rating distribution, top movies, genre charts |
| Model Evaluation | MAE & RMSE on held-out test split |

## 📁 Project Structure

```
movie_recommender_pro/
├── app.py            # Streamlit UI (4 pages)
├── recommender.py    # ML models (CF, CB, Hybrid)
├── data_loader.py    # Data download & preprocessing
├── requirements.txt  # Dependencies
└── README.md
```

## ⚙️ Setup & Run

### 1. Create virtual environment
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Mac/Linux
source venv/bin/activate
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the app
```bash
streamlit run app.py
```

The MovieLens 100K dataset downloads automatically on first run (~5 MB).

## 🧠 ML Architecture

```
User–Movie Matrix
      │
      ▼
 TruncatedSVD          TF-IDF (genres)
(Collaborative)        (Content-Based)
      │                      │
      │   60%           40%  │
      └──────── Hybrid ──────┘
                   │
                   ▼
           Top-N Recommendations
```

## 📊 Dataset
- **100,000** ratings from **943 users** on **1,682 movies**
- Ratings scale: 1–5 stars
- Source: [MovieLens](https://grouplens.org/datasets/movielens/100k/)

## 🔧 No build tools required
Uses only `scikit-learn`, `pandas`, `numpy`, `plotly`, and `streamlit` — **no C++ compilation needed**.
