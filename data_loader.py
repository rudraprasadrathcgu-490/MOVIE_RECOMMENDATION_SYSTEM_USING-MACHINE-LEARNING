"""
data_loader.py
--------------
Downloads and preprocesses the MovieLens 100K dataset.
Auto-downloads on first run; caches locally afterward.
"""

import os
import zipfile
import requests
import pandas as pd
import numpy as np

MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
DATA_DIR = "ml-100k"


def download_data():
    """Download MovieLens 100K if not already present."""
    if not os.path.exists(DATA_DIR):
        print("📥 Downloading MovieLens 100K dataset...")
        response = requests.get(MOVIELENS_URL, stream=True)
        with open("ml-100k.zip", "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        with zipfile.ZipFile("ml-100k.zip", "r") as z:
            z.extractall(".")
        os.remove("ml-100k.zip")
        print("✅ Dataset downloaded successfully.")
    else:
        print("✅ Dataset already present.")


def load_ratings():
    """Load ratings data."""
    download_data()
    ratings = pd.read_csv(
        os.path.join(DATA_DIR, "u.data"),
        sep="\t",
        names=["user_id", "movie_id", "rating", "timestamp"],
    )
    return ratings


def load_movies():
    """Load movie metadata."""
    download_data()
    genre_cols = [
        "unknown", "Action", "Adventure", "Animation", "Children",
        "Comedy", "Crime", "Documentary", "Drama", "Fantasy",
        "Film-Noir", "Horror", "Musical", "Mystery", "Romance",
        "Sci-Fi", "Thriller", "War", "Western",
    ]
    movies = pd.read_csv(
        os.path.join(DATA_DIR, "u.item"),
        sep="|",
        encoding="latin-1",
        names=["movie_id", "title", "release_date", "video_release_date",
               "imdb_url"] + genre_cols,
    )
    movies["genres"] = movies[genre_cols].apply(
        lambda row: "|".join([g for g, v in zip(genre_cols, row) if v == 1]),
        axis=1,
    )
    return movies[["movie_id", "title", "release_date", "genres"]]


def load_users():
    """Load user demographic data."""
    download_data()
    users = pd.read_csv(
        os.path.join(DATA_DIR, "u.user"),
        sep="|",
        names=["user_id", "age", "gender", "occupation", "zip_code"],
    )
    return users


def build_user_item_matrix(ratings: pd.DataFrame):
    """Build a user–item pivot matrix."""
    matrix = ratings.pivot_table(
        index="user_id", columns="movie_id", values="rating"
    )
    return matrix


def get_movie_stats(ratings: pd.DataFrame, movies: pd.DataFrame):
    """Return movies enriched with avg rating and vote count."""
    stats = (
        ratings.groupby("movie_id")
        .agg(avg_rating=("rating", "mean"), num_ratings=("rating", "count"))
        .reset_index()
    )
    return movies.merge(stats, on="movie_id", how="left").fillna(0)
