"""
recommender.py
--------------
Three recommendation strategies:
  1. Collaborative Filtering  – SVD on the user-item matrix (sklearn)
  2. Content-Based Filtering  – TF-IDF on movie genres
  3. Hybrid                   – weighted blend of both
"""

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ─────────────────────────────────────────────
# 1. Collaborative Filtering (SVD)
# ─────────────────────────────────────────────

class CollaborativeFilter:
    """
    Matrix-factorisation collaborative filter using TruncatedSVD.
    Fills missing ratings with the global mean before decomposition.
    """

    def __init__(self, n_components: int = 50):
        self.n_components = n_components
        self.svd = TruncatedSVD(n_components=n_components, random_state=42)
        self.user_item_matrix = None
        self.filled_matrix = None
        self.reconstructed = None
        self.user_ids = None
        self.movie_ids = None
        self.global_mean = 0.0

    def fit(self, user_item_matrix: pd.DataFrame):
        self.user_item_matrix = user_item_matrix
        self.user_ids = user_item_matrix.index.tolist()
        self.movie_ids = user_item_matrix.columns.tolist()
        self.global_mean = user_item_matrix.stack().mean()

        # Fill NaN with global mean
        self.filled_matrix = user_item_matrix.fillna(self.global_mean).values

        # Fit SVD
        U = self.svd.fit_transform(self.filled_matrix)
        Sigma = np.diag(self.svd.singular_values_)
        Vt = self.svd.components_

        self.reconstructed = U @ Sigma @ Vt
        print(f"✅ SVD fitted | explained variance: "
              f"{self.svd.explained_variance_ratio_.sum():.2%}")

    def predict_rating(self, user_id: int, movie_id: int) -> float:
        """Predict the rating a user would give to a movie."""
        if user_id not in self.user_ids or movie_id not in self.movie_ids:
            return self.global_mean
        u_idx = self.user_ids.index(user_id)
        m_idx = self.movie_ids.index(movie_id)
        pred = self.reconstructed[u_idx, m_idx]
        return float(np.clip(pred, 1, 5))

    def recommend(self, user_id: int, movies_df: pd.DataFrame,
                  ratings_df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
        """Return top-N unseen movie recommendations for a user."""
        if user_id not in self.user_ids:
            return pd.DataFrame()

        u_idx = self.user_ids.index(user_id)
        pred_row = self.reconstructed[u_idx]

        # Movies the user has already rated
        seen = set(
            ratings_df[ratings_df["user_id"] == user_id]["movie_id"].tolist()
        )

        results = []
        for m_idx, movie_id in enumerate(self.movie_ids):
            if movie_id not in seen:
                results.append(
                    {"movie_id": movie_id,
                     "predicted_rating": np.clip(pred_row[m_idx], 1, 5)}
                )

        recs = (
            pd.DataFrame(results)
            .sort_values("predicted_rating", ascending=False)
            .head(top_n)
            .merge(movies_df, on="movie_id")
        )
        return recs

    def evaluate(self, test_df: pd.DataFrame) -> dict:
        """MAE and RMSE on a test split."""
        preds, actuals = [], []
        for _, row in test_df.iterrows():
            preds.append(self.predict_rating(
                int(row["user_id"]), int(row["movie_id"])
            ))
            actuals.append(row["rating"])
        mae = mean_absolute_error(actuals, preds)
        rmse = np.sqrt(mean_squared_error(actuals, preds))
        return {"MAE": round(mae, 4), "RMSE": round(rmse, 4)}


# ─────────────────────────────────────────────
# 2. Content-Based Filtering (TF-IDF)
# ─────────────────────────────────────────────

class ContentBasedFilter:
    """
    Recommends movies similar to a given movie using
    TF-IDF vectors of genre strings.
    """

    def __init__(self):
        self.tfidf = TfidfVectorizer(token_pattern=r"[^|]+")
        self.sim_matrix = None
        self.movies_df = None
        self.movie_ids = None

    def fit(self, movies_df: pd.DataFrame):
        self.movies_df = movies_df.copy().reset_index(drop=True)
        self.movie_ids = self.movies_df["movie_id"].tolist()

        genre_strings = self.movies_df["genres"].fillna("unknown")
        tfidf_matrix = self.tfidf.fit_transform(genre_strings)
        self.sim_matrix = cosine_similarity(tfidf_matrix)
        print("✅ Content-based TF-IDF model fitted.")

    def similar_movies(self, movie_id: int, top_n: int = 10) -> pd.DataFrame:
        """Return movies most similar to the given movie."""
        if movie_id not in self.movie_ids:
            return pd.DataFrame()
        idx = self.movie_ids.index(movie_id)
        scores = list(enumerate(self.sim_matrix[idx]))
        scores = sorted(scores, key=lambda x: x[1], reverse=True)[1: top_n + 1]
        indices = [i for i, _ in scores]
        sim_scores = [s for _, s in scores]
        recs = self.movies_df.iloc[indices].copy()
        recs["similarity_score"] = sim_scores
        return recs[["movie_id", "title", "genres", "similarity_score"]]

    def recommend_for_user(self, user_id: int, ratings_df: pd.DataFrame,
                           top_n: int = 10) -> pd.DataFrame:
        """
        Build a user profile from their top-rated movies and find
        globally similar unseen movies.
        """
        user_ratings = ratings_df[ratings_df["user_id"] == user_id]
        if user_ratings.empty:
            return pd.DataFrame()

        top_movies = (
            user_ratings.sort_values("rating", ascending=False)
            .head(5)["movie_id"].tolist()
        )
        seen = set(user_ratings["movie_id"].tolist())

        # Aggregate similarity scores across top-rated movies
        agg = {}
        for mid in top_movies:
            if mid not in self.movie_ids:
                continue
            idx = self.movie_ids.index(mid)
            for j, score in enumerate(self.sim_matrix[idx]):
                cand = self.movie_ids[j]
                if cand not in seen:
                    agg[cand] = agg.get(cand, 0) + score

        if not agg:
            return pd.DataFrame()

        recs = (
            pd.DataFrame(list(agg.items()),
                         columns=["movie_id", "content_score"])
            .sort_values("content_score", ascending=False)
            .head(top_n)
            .merge(self.movies_df[["movie_id", "title", "genres"]],
                   on="movie_id")
        )
        return recs


# ─────────────────────────────────────────────
# 3. Hybrid Recommender
# ─────────────────────────────────────────────

class HybridRecommender:
    """
    Blends collaborative and content-based scores with
    configurable weights (default 60 % CF, 40 % CB).
    """

    def __init__(self, cf_weight: float = 0.6, cb_weight: float = 0.4):
        self.cf = CollaborativeFilter(n_components=50)
        self.cb = ContentBasedFilter()
        self.cf_weight = cf_weight
        self.cb_weight = cb_weight
        self._fitted = False

    def fit(self, user_item_matrix: pd.DataFrame, movies_df: pd.DataFrame):
        self.cf.fit(user_item_matrix)
        self.cb.fit(movies_df)
        self._fitted = True

    def recommend(self, user_id: int, movies_df: pd.DataFrame,
                  ratings_df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
        """Hybrid top-N recommendations."""
        cf_recs = self.cf.recommend(
            user_id, movies_df, ratings_df, top_n=top_n * 3
        )
        cb_recs = self.cb.recommend_for_user(
            user_id, ratings_df, top_n=top_n * 3
        )

        if cf_recs.empty:
            return cb_recs.head(top_n)
        if cb_recs.empty:
            return cf_recs.head(top_n)

        # Normalise scores to [0, 1]
        cf_recs = cf_recs.copy()
        cf_recs["cf_norm"] = (cf_recs["predicted_rating"] - 1) / 4

        cb_recs = cb_recs.copy()
        max_cb = cb_recs["content_score"].max()
        cb_recs["cb_norm"] = (
            cb_recs["content_score"] / max_cb if max_cb > 0 else 0
        )

        merged = cf_recs[["movie_id", "title", "genres",
                           "cf_norm", "predicted_rating"]].merge(
            cb_recs[["movie_id", "cb_norm"]], on="movie_id", how="outer"
        ).fillna(0)

        merged["hybrid_score"] = (
            self.cf_weight * merged["cf_norm"]
            + self.cb_weight * merged["cb_norm"]
        )

        return (
            merged.sort_values("hybrid_score", ascending=False)
            .head(top_n)
            .reset_index(drop=True)
        )

    def predict_rating(self, user_id: int, movie_id: int) -> float:
        return self.cf.predict_rating(user_id, movie_id)

    def evaluate(self, test_df: pd.DataFrame) -> dict:
        return self.cf.evaluate(test_df)
