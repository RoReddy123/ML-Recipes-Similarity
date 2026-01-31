    
"""
Recipe preference pipeline

This script turns recipes and user profiles into vector representations,
trains a neural network to predict whether a user will like a recipe,
and generates per-user ranked lists without requiring a UI runtime.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None


ARTIFACT_DIR = Path("artifacts")
RECIPE_FEATURES_PATH = ARTIFACT_DIR / "recipe_features.npz"
USER_VECTORS_PATH = ARTIFACT_DIR / "user_vectors.pkl"
MODEL_PATH = ARTIFACT_DIR / "preference_model.pt"
DATA_SPLIT_PATH = ARTIFACT_DIR / "preference_dataset.npz"
METRICS_PATH = ARTIFACT_DIR / "training_metrics.json"
NCF_MODEL_PATH = ARTIFACT_DIR / "ncf_model.pt"
NCF_META_PATH = ARTIFACT_DIR / "ncf_meta.pkl"
NCF_METRICS_PATH = ARTIFACT_DIR / "ncf_metrics.json"
DEFAULT_PIPELINE_CONFIG = {
    "recipes_csv": "recipes.csv",
    "users_csv": "users.csv",
    "interactions_csv": "interactions.csv",
    "output_path": str(ARTIFACT_DIR / "recommendations.json"),
    "max_tfidf_features": 1000,
    "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
    "use_sentence_embeddings": True,
    "negative_sampling": 1,
    "train_epochs": 10,
    "train_batch_size": 256,
    "train_lr": 1e-3,
    "use_cuda": False,
    "ncf_epochs": 10,
    "ncf_batch_size": 1024,
    "ncf_lr": 1e-3,
    "ncf_embed_dim": 64,
    "ncf_hidden_dims": (128, 64),
    "ncf_threshold": 5,
    "top_k": 10,
}


def ensure_artifact_dir() -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)


def preprocess_text(text: str) -> str:
    if pd.isna(text):
        return ""
    cleaned = (
        str(text)
        .lower()
        .replace("\n", " ")
        .replace("  ", " ")
        .strip()
    )
    return cleaned


class RecipeFeatureExtractor:
    def __init__(
        self,
        max_tfidf_features: int = 1000,
        use_sentence_embeddings: bool = True,
        embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        self.max_tfidf_features = max_tfidf_features
        self.use_sentence_embeddings = use_sentence_embeddings
        self.embedding_model_name = embedding_model_name
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.scaler = StandardScaler()
        self.embedding_model = None

    def _load_embedding_model(self):
        if not self.use_sentence_embeddings:
            return None
        if SentenceTransformer is None:
            print("sentence-transformers not installed; skipping embeddings.")
            self.use_sentence_embeddings = False
            return None
        if self.embedding_model is None:
            print(f"Loading embeddings model {self.embedding_model_name} ...")
            self.embedding_model = SentenceTransformer(self.embedding_model_name)
        return self.embedding_model

    def build(self, recipes_csv: Path) -> Dict[str, np.ndarray]:
        df = pd.read_csv(recipes_csv)
        if "recipe_id" not in df.columns:
            df["recipe_id"] = df.index.astype(str)

        df["ingredients_clean"] = df["ingredients"].apply(preprocess_text)

        self.vectorizer = TfidfVectorizer(
            max_features=self.max_tfidf_features,
            ngram_range=(1, 2),
            stop_words="english",
            min_df=2,
            max_df=0.9,
        )
        tfidf_matrix = self.vectorizer.fit_transform(df["ingredients_clean"]).toarray()

        numeric_cols = ["servings", "rating", "total_time_minutes"]
        numeric_data = []
        for col in numeric_cols:
            if col == "total_time_minutes" and "total_time" in df.columns:
                numeric_data.append(
                    df["total_time"]
                    .fillna(0)
                    .astype(str)
                    .str.extract(r"(\d+)")[0]
                    .astype(float)
                    .fillna(0)
                    .to_numpy()
                )
            else:
                numeric_data.append(
                    pd.to_numeric(df.get(col, 0), errors="coerce").fillna(0).to_numpy()
                )
        numeric_matrix = np.column_stack(numeric_data)
        numeric_matrix = self.scaler.fit_transform(numeric_matrix)

        embedding_matrix = np.empty((len(df), 0))
        if self.use_sentence_embeddings:
            model = self._load_embedding_model()
            if model is not None:
                corpus = (
                    df["recipe_name"].fillna("") + " [SEP] " +
                    df["ingredients"].fillna("") + " [SEP] " +
                    df["directions"].fillna("")
                )
                print("Encoding sentence embeddings ...")
                embedding_matrix = model.encode(
                    corpus.tolist(),
                    batch_size=64,
                    show_progress_bar=True,
                )

        feature_matrix = np.hstack(
            [block for block in (tfidf_matrix, embedding_matrix, numeric_matrix) if block.size > 0]
        )

        return {
            "recipe_ids": df["recipe_id"].to_numpy(),
            "feature_matrix": feature_matrix,
        }


class UserProfileEncoder:
    def __init__(
        self,
        categorical_cols: Optional[List[str]] = None,
        numeric_cols: Optional[List[str]] = None,
    ) -> None:
        self.categorical_cols = categorical_cols or ["diet_type", "fav_cuisine", "skill_level"]
        self.numeric_cols = numeric_cols or ["max_time_minutes", "servings_preference", "spice_tolerance"]
        self.pipeline: Optional[ColumnTransformer] = None

    def fit_transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        df = df.copy()
        if "user_id" not in df.columns:
            df["user_id"] = df.index.astype(str)

        all_numeric = [pd.to_numeric(df.get(col, 0), errors="coerce").fillna(0) for col in self.numeric_cols]
        for col, series in zip(self.numeric_cols, all_numeric):
            df[col] = series

        self.pipeline = ColumnTransformer(
            transformers=[
                ("cat", OneHotEncoder(handle_unknown="ignore"), self.categorical_cols),
                ("num", StandardScaler(), self.numeric_cols),
            ]
        )
        matrix = self.pipeline.fit_transform(df[self.categorical_cols + self.numeric_cols])
        if hasattr(matrix, "toarray"):
            matrix = matrix.toarray()
        return df["user_id"].to_numpy(), matrix

    def transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        if self.pipeline is None:
            raise ValueError("Pipeline not fitted. Call fit_transform first.")
        if "user_id" not in df.columns:
            df["user_id"] = df.index.astype(str)
        matrix = self.pipeline.transform(df[self.categorical_cols + self.numeric_cols])
        if hasattr(matrix, "toarray"):
            matrix = matrix.toarray()
        return df["user_id"].to_numpy(), matrix


class PreferenceDatasetBuilder:
    def __init__(self, recipe_features: Dict[str, np.ndarray], user_vectors: Dict[str, np.ndarray]):
        self.recipe_ids = recipe_features["recipe_ids"]
        self.recipe_matrix = recipe_features["feature_matrix"]
        self.user_vectors = user_vectors
        self.recipe_index = {rid: idx for idx, rid in enumerate(self.recipe_ids)}

    def _vector_for_recipe(self, recipe_id: str) -> Optional[np.ndarray]:
        idx = self.recipe_index.get(str(recipe_id))
        if idx is None:
            return None
        return self.recipe_matrix[idx]

    def build_pairs(
        self,
        interactions_csv: Path,
        negative_sampling: int = 1,
        random_state: int = 42,
    ) -> Tuple[np.ndarray, np.ndarray]:
        interactions = pd.read_csv(interactions_csv)
        records: List[np.ndarray] = []
        labels: List[int] = []

        rng = np.random.RandomState(random_state)

        for _, row in interactions.iterrows():
            user_id = str(row["user_id"])
            recipe_id = str(row["recipe_id"])
            label = int(row.get("label", 1))

            user_vec = self.user_vectors.get(user_id)
            recipe_vec = self._vector_for_recipe(recipe_id)

            if user_vec is None or recipe_vec is None:
                continue

            feature_vec = np.concatenate([user_vec, recipe_vec])
            records.append(feature_vec)
            labels.append(label)

            if label == 1 and negative_sampling > 0:
                for _ in range(negative_sampling):
                    neg_recipe = rng.choice(self.recipe_ids)
                    neg_vec = self._vector_for_recipe(neg_recipe)
                    if neg_vec is None:
                        continue
                    neg_feature_vec = np.concatenate([user_vec, neg_vec])
                    records.append(neg_feature_vec)
                    labels.append(0)

        if not records:
            raise ValueError("No valid user/recipe pairs were produced. Check your inputs.")

        return np.vstack(records), np.array(labels)


class PreferenceNet(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: Tuple[int, ...] = (512, 256)) -> None:
        super().__init__()
        layers: List[nn.Module] = []
        prev_dim = input_dim
        for dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(p=0.2))
            prev_dim = dim
        layers.append(nn.Linear(prev_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(x))


class NeuralCF(nn.Module):
    def __init__(
        self,
        num_users: int,
        num_items: int,
        embed_dim: int = 64,
        hidden_dims: Tuple[int, ...] = (128, 64),
    ) -> None:
        super().__init__()
        self.user_embedding = nn.Embedding(num_users, embed_dim)
        self.item_embedding = nn.Embedding(num_items, embed_dim)

        layers: List[nn.Module] = []
        prev_dim = embed_dim * 2
        for dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(p=0.2))
            prev_dim = dim
        layers.append(nn.Linear(prev_dim, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, user_indices: torch.Tensor, item_indices: torch.Tensor) -> torch.Tensor:
        user_vec = self.user_embedding(user_indices)
        item_vec = self.item_embedding(item_indices)
        x = torch.cat([user_vec, item_vec], dim=1)
        return torch.sigmoid(self.mlp(x))


def build_ncf_dataset(interactions_csv: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, int], Dict[str, int]]:
    interactions = pd.read_csv(interactions_csv)
    interactions["user_id"] = interactions["user_id"].astype(str)
    interactions["recipe_id"] = interactions["recipe_id"].astype(str)
    user_ids = sorted(interactions["user_id"].unique())
    item_ids = sorted(interactions["recipe_id"].unique())
    user_to_idx = {uid: idx for idx, uid in enumerate(user_ids)}
    item_to_idx = {iid: idx for idx, iid in enumerate(item_ids)}

    user_indices = interactions["user_id"].map(user_to_idx).to_numpy()
    item_indices = interactions["recipe_id"].map(item_to_idx).to_numpy()
    labels = interactions.get("label", pd.Series(np.ones(len(interactions)))).astype(float).to_numpy()
    return user_indices, item_indices, labels, user_to_idx, item_to_idx


def train_preference_model(
    features: np.ndarray,
    labels: np.ndarray,
    epochs: int = 10,
    batch_size: int = 256,
    lr: float = 1e-3,
    device: str = "cpu",
) -> Tuple[PreferenceNet, Dict[str, float]]:
    X_train, X_val, y_train, y_val = train_test_split(
        features, labels, test_size=0.2, stratify=labels, random_state=42
    )

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train).float(), torch.from_numpy(y_train).float()),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_val).float(), torch.from_numpy(y_val).float()),
        batch_size=batch_size,
        shuffle=False,
    )

    model = PreferenceNet(input_dim=features.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCELoss()

    best_val_loss = float("inf")
    metrics = {}

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device).unsqueeze(1)
            optimizer.zero_grad()
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * xb.size(0)
        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device).unsqueeze(1)
                preds = model(xb)
                val_loss += criterion(preds, yb).item() * xb.size(0)
                all_preds.append(preds.cpu().numpy().flatten())
                all_labels.append(yb.cpu().numpy().flatten())

        val_loss /= len(val_loader.dataset)
        preds_concat = np.concatenate(all_preds)
        labels_concat = np.concatenate(all_labels)
        auc = float((labels_concat == labels_concat).any() and
                    (np.unique(labels_concat).size > 1) and
                    sklearn_auc(labels_concat, preds_concat) or 0.0)

        print(f"Epoch {epoch+1}/{epochs} - train_loss={train_loss:.4f} val_loss={val_loss:.4f} auc={auc:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            metrics = {
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_auc": auc,
            }
            torch.save(model.state_dict(), MODEL_PATH)

    return model, metrics


def sklearn_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    try:
        return float(roc_auc_score(y_true, y_score))
    except ValueError:
        return 0.0


def train_ncf(
    interactions_csv: Path,
    embed_dim: int = 64,
    hidden_dims: Tuple[int, ...] = (128, 64),
    epochs: int = 10,
    batch_size: int = 1024,
    lr: float = 1e-3,
    device: str = "cpu",
) -> Dict[str, float]:
    ensure_artifact_dir()
    user_idx, item_idx, labels, user_to_idx, item_to_idx = build_ncf_dataset(interactions_csv)
    indices = np.arange(len(labels))
    train_idx, val_idx = train_test_split(
        indices,
        test_size=0.2,
        stratify=labels,
        random_state=42,
    )

    def make_loader(selected_idx: np.ndarray, shuffle: bool) -> DataLoader:
        users = torch.from_numpy(user_idx[selected_idx]).long()
        items = torch.from_numpy(item_idx[selected_idx]).long()
        labs = torch.from_numpy(labels[selected_idx]).float()
        dataset = TensorDataset(users, items, labs)
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

    train_loader = make_loader(train_idx, True)
    val_loader = make_loader(val_idx, False)

    num_users = len(user_to_idx)
    num_items = len(item_to_idx)
    model = NeuralCF(num_users, num_items, embed_dim=embed_dim, hidden_dims=hidden_dims).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCELoss()

    best_val_loss = float("inf")
    best_metrics: Dict[str, float] = {}

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for user_batch, item_batch, label_batch in train_loader:
            user_batch = user_batch.to(device)
            item_batch = item_batch.to(device)
            label_batch = label_batch.to(device).unsqueeze(1)
            optimizer.zero_grad()
            preds = model(user_batch, item_batch)
            loss = criterion(preds, label_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * user_batch.size(0)
        train_loss = total_loss / len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for user_batch, item_batch, label_batch in val_loader:
                user_batch = user_batch.to(device)
                item_batch = item_batch.to(device)
                label_batch = label_batch.to(device).unsqueeze(1)
                preds = model(user_batch, item_batch)
                loss = criterion(preds, label_batch)
                val_loss += loss.item() * user_batch.size(0)
                all_preds.append(preds.cpu().numpy().flatten())
                all_labels.append(label_batch.cpu().numpy().flatten())
        val_loss /= len(val_loader.dataset)
        preds_concat = np.concatenate(all_preds)
        labels_concat = np.concatenate(all_labels)
        auc = sklearn_auc(labels_concat, preds_concat)
        print(f"[NCF] Epoch {epoch+1}/{epochs} train_loss={train_loss:.4f} val_loss={val_loss:.4f} auc={auc:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), NCF_MODEL_PATH)
            meta = build_ncf_meta(
                interactions_csv,
                user_to_idx,
                item_to_idx,
                embed_dim=embed_dim,
                hidden_dims=hidden_dims,
            )
            ensure_artifact_dir()
            with open(NCF_META_PATH, "wb") as f:
                pickle.dump(meta, f)
            best_metrics = {
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_auc": auc,
                "num_users": num_users,
                "num_items": num_items,
            }

    return best_metrics


def build_ncf_meta(
    interactions_csv: Path,
    user_to_idx: Dict[str, int],
    item_to_idx: Dict[str, int],
    embed_dim: int,
    hidden_dims: Tuple[int, ...],
) -> Dict[str, Dict]:
    df = pd.read_csv(interactions_csv)
    df["user_id"] = df["user_id"].astype(str)
    df["recipe_id"] = df["recipe_id"].astype(str)
    df["label"] = df.get("label", pd.Series(np.ones(len(df)))).astype(int)

    interaction_counts = df.groupby("user_id")["recipe_id"].count().to_dict()
    positives = (
        df[df["label"] > 0]
        .groupby("user_id")["recipe_id"]
        .apply(lambda s: sorted(set(s)))
        .to_dict()
    )

    idx_to_item = {idx: item_id for item_id, idx in item_to_idx.items()}

    return {
        "user_to_idx": user_to_idx,
        "item_to_idx": item_to_idx,
        "idx_to_item": idx_to_item,
        "interaction_counts": interaction_counts,
        "positive_items": positives,
        "embed_dim": embed_dim,
        "hidden_dims": hidden_dims,
    }


def load_user_vectors(path: Path) -> Dict[str, np.ndarray]:
    with open(path, "rb") as f:
        return pickle.load(f)


def save_user_vectors(path: Path, user_ids: np.ndarray, vectors: np.ndarray, encoder: UserProfileEncoder) -> None:
    ensure_artifact_dir()
    payload = {
        "user_ids": user_ids,
        "vectors": vectors,
        "encoder": encoder,
    }
    with open(path, "wb") as f:
        pickle.dump(payload, f)


def load_ncf_components(device: str = "cpu") -> Tuple[Optional[NeuralCF], Optional[Dict]]:
    if not (NCF_MODEL_PATH.exists() and NCF_META_PATH.exists()):
        return None, None
    with open(NCF_META_PATH, "rb") as f:
        meta = pickle.load(f)
    num_users = len(meta["user_to_idx"])
    num_items = len(meta["item_to_idx"])
    model = NeuralCF(
        num_users,
        num_items,
        embed_dim=meta.get("embed_dim", 64),
        hidden_dims=tuple(meta.get("hidden_dims", (128, 64))),
    )
    model.load_state_dict(torch.load(NCF_MODEL_PATH, map_location=device))
    model.to(device)
    return model, meta


def recommend_with_feature_model(
    model: PreferenceNet,
    user_vectors: Dict[str, np.ndarray],
    recipe_features: Dict[str, np.ndarray],
    top_k: int = 10,
    device: str = "cpu",
) -> Dict[str, List[Tuple[str, float]]]:
    model.eval()
    recipe_ids = recipe_features["recipe_ids"]
    recipe_matrix = recipe_features["feature_matrix"]

    recommendations: Dict[str, List[Tuple[str, float]]] = {}
    with torch.no_grad():
        recipe_tensor = torch.from_numpy(recipe_matrix).float().to(device)
        for user_id, user_vec in user_vectors.items():
            user_tensor = torch.from_numpy(user_vec).float().to(device)
            user_tile = user_tensor.repeat(recipe_tensor.size(0), 1)
            inputs = torch.cat([user_tile, recipe_tensor], dim=1)
            scores = model(inputs).cpu().numpy().flatten()
            top_indices = scores.argsort()[::-1][:top_k]
            recommendations[user_id] = [
                (str(recipe_ids[idx]), float(scores[idx])) for idx in top_indices
            ]
    return recommendations


def recommend_with_ncf_model(
    model: NeuralCF,
    meta: Dict[str, Dict],
    user_id: str,
    top_k: int = 10,
    device: str = "cpu",
    exclude_consumed: bool = True,
) -> Optional[List[Tuple[str, float]]]:
    user_to_idx = meta["user_to_idx"]
    if user_id not in user_to_idx:
        return None

    idx_to_item = meta["idx_to_item"]
    num_items = len(idx_to_item)
    user_idx = user_to_idx[user_id]

    user_tensor = torch.full((num_items,), user_idx, dtype=torch.long, device=device)
    item_tensor = torch.arange(num_items, dtype=torch.long, device=device)

    model.eval()
    with torch.no_grad():
        scores = model(user_tensor, item_tensor).cpu().numpy().flatten()

    consumed = set(meta.get("positive_items", {}).get(user_id, [])) if exclude_consumed else set()
    ranked_indices = scores.argsort()[::-1]

    results: List[Tuple[str, float]] = []
    for idx in ranked_indices:
        recipe_id = idx_to_item[idx]
        if exclude_consumed and recipe_id in consumed:
                continue
        results.append((recipe_id, float(scores[idx])))
        if len(results) >= top_k:
            break
    return results


def train_personal_ncf(
    interactions_df: pd.DataFrame,
    recipe_ids: np.ndarray,
    embed_dim: int = 32,
    epochs: int = 50,
    batch_size: int = 16,
    lr: float = 5e-3,
    device: str = "cpu",
) -> Tuple[NeuralCF, Dict[str, Dict]]:
    interactions_df = interactions_df.copy()
    interactions_df["recipe_id"] = interactions_df["recipe_id"].astype(str)
    recipe_ids = np.asarray(recipe_ids).astype(str)
    user_ids = interactions_df["user_id"].unique().tolist()
    user_to_idx = {uid: idx for idx, uid in enumerate(user_ids)}
    item_to_idx = {rid: idx for idx, rid in enumerate(recipe_ids)}

    user_idx = interactions_df["user_id"].map(user_to_idx).to_numpy()
    item_idx = interactions_df["recipe_id"].map(item_to_idx).to_numpy()
    labels = interactions_df["label"].astype(float).to_numpy()

    dataset = TensorDataset(
        torch.from_numpy(user_idx).long(),
        torch.from_numpy(item_idx).long(),
        torch.from_numpy(labels).float(),
    )
    loader = DataLoader(dataset, batch_size=min(batch_size, len(dataset)), shuffle=True)

    model = NeuralCF(len(user_to_idx), len(item_to_idx), embed_dim=embed_dim, hidden_dims=(64, 32)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCELoss()

    for _ in range(epochs):
        model.train()
        for u_batch, i_batch, y_batch in loader:
            u_batch = u_batch.to(device)
            i_batch = i_batch.to(device)
            y_batch = y_batch.to(device).unsqueeze(1)
            optimizer.zero_grad()
            preds = model(u_batch, i_batch)
            loss = criterion(preds, y_batch)
            loss.backward()
            optimizer.step()

    meta = {
        "user_to_idx": user_to_idx,
        "item_to_idx": item_to_idx,
        "idx_to_item": {idx: rid for rid, idx in item_to_idx.items()},
        "interaction_counts": interactions_df.groupby("user_id").size().to_dict(),
        "positive_items": interactions_df[interactions_df["label"] > 0]
        .groupby("user_id")["recipe_id"]
        .apply(lambda s: list(sorted(set(s))))
        .to_dict(),
    }
    return model, meta


def save_recommendations(path: Path, recs: Dict[str, List[Tuple[str, float]]]) -> None:
    ensure_artifact_dir()
    with open(path, "w") as f:
        json.dump(recs, f, indent=2)


def cli_build_recipe_features(args: argparse.Namespace) -> None:
    extractor = RecipeFeatureExtractor(
        max_tfidf_features=args.max_tfidf_features,
        use_sentence_embeddings=not args.no_sentence_embeddings,
        embedding_model_name=args.embedding_model,
    )
    features = extractor.build(Path(args.recipes_csv))
    ensure_artifact_dir()
    np.savez(RECIPE_FEATURES_PATH, **features)
    with open(ARTIFACT_DIR / "recipe_vectorizer.pkl", "wb") as f:
        pickle.dump(
            {
                "vectorizer": extractor.vectorizer,
                "scaler": extractor.scaler,
                "use_sentence_embeddings": extractor.use_sentence_embeddings,
                "embedding_model_name": extractor.embedding_model_name,
            },
            f,
        )
    print(f"Saved recipe features to {RECIPE_FEATURES_PATH}")


def cli_build_user_vectors(args: argparse.Namespace) -> None:
    df = pd.read_csv(args.users_csv)
    encoder = UserProfileEncoder()
    user_ids, vectors = encoder.fit_transform(df)
    ensure_artifact_dir()
    save_user_vectors(USER_VECTORS_PATH, user_ids, vectors, encoder)
    print(f"Saved {len(user_ids)} user vectors to {USER_VECTORS_PATH}")


def cli_interactive_demo(args: argparse.Namespace) -> None:
    recipes_path = Path(args.recipes_csv)
    if not recipes_path.exists():
        raise FileNotFoundError(f"Recipes file '{recipes_path}' not found.")

    recipe_df = pd.read_csv(recipes_path)
    if "recipe_id" not in recipe_df.columns:
        recipe_df["recipe_id"] = recipe_df.index.astype(str)
    recipe_df["recipe_id"] = recipe_df["recipe_id"].astype(str)

    profile = {
        "user_id": args.user_id,
        "diet_type": args.diet_type,
        "fav_cuisine": args.fav_cuisine,
        "skill_level": args.skill_level,
        "max_time_minutes": args.max_time_minutes,
        "servings_preference": args.servings_preference,
        "spice_tolerance": args.spice_tolerance,
    }
    print("Loaded demo user profile:")
    for key, value in profile.items():
        if key == "user_id":
            continue
        print(f"  {key.replace('_', ' ').title()}: {value}")

    extractor = RecipeFeatureExtractor(
        max_tfidf_features=args.max_tfidf_features,
        use_sentence_embeddings=False,
    )
    features = extractor.build(recipes_path)
    recipe_ids = features["recipe_ids"].astype(str)

    def _select_initial_candidates() -> pd.DataFrame:
        df = recipe_df
        if args.fav_cuisine and "cuisine_path" in df.columns:
            mask = df["cuisine_path"].fillna("").str.contains(args.fav_cuisine, case=False, na=False)
            subset = df[mask]
            if len(subset) >= args.initial_count:
                return subset.head(args.initial_count)
        if "rating" in df.columns:
            return df.sort_values(by="rating", ascending=False).head(args.initial_count)
        return df.head(args.initial_count)

    interactions: List[Dict[str, object]] = []
    asked_ids: set = set()

    def _prompt_for_recipe(row: pd.Series, label_prefix: str) -> None:
        rid = row["recipe_id"]
        asked_ids.add(rid)
        while True:
            response = input(
                f"{label_prefix} '{row['recipe_name']}' (rating {row.get('rating', 'N/A')}): "
                "Do you like it? [y/n/skip]: "
            ).strip().lower()
            if not response or response.startswith("s"):
                return
            if response.startswith("y"):
                interactions.append({"user_id": args.user_id, "recipe_id": rid, "label": 1})
                return
            if response.startswith("n"):
                interactions.append({"user_id": args.user_id, "recipe_id": rid, "label": 0})
                return
            print("Please answer with 'y', 'n', or 'skip'.")

    print("\nFirst, react to a few initial suggestions so the model learns your taste.")
    initial_candidates = _select_initial_candidates()
    for idx, (_, candidate) in enumerate(initial_candidates.iterrows(), start=1):
        _prompt_for_recipe(candidate, f"Suggestion #{idx}")

    rng = np.random.RandomState(args.random_seed)
    while (
        len(interactions) < args.min_interactions
        or len({entry["label"] for entry in interactions}) == 1
    ) and len(interactions) < args.max_interactions:
        candidate = recipe_df.sample(1, random_state=rng).iloc[0]
        if candidate["recipe_id"] in asked_ids:
            continue
        _prompt_for_recipe(candidate, "Additional option")

    if len(interactions) < 2 or len({entry["label"] for entry in interactions}) == 1:
        print("\nNeed at least one like and one dislike to train the NCF model. Please rerun and provide diverse feedback.")
        return

    interactions_df = pd.DataFrame(interactions)
    device = "cuda" if args.use_cuda and torch.cuda.is_available() else "cpu"
    model, meta = train_personal_ncf(
        interactions_df,
        recipe_ids=recipe_ids,
        embed_dim=args.ncf_embed_dim,
        epochs=args.ncf_epochs,
        batch_size=args.ncf_batch_size,
        lr=args.ncf_lr,
        device=device,
    )
    recs = recommend_with_ncf_model(
        model,
        meta,
        user_id=args.user_id,
        top_k=args.top_k + len(interactions),  # request extra then filter
        device=device,
        exclude_consumed=True,
    ) or []

    seen = set(interactions_df["recipe_id"])
    filtered = [(rid, score) for rid, score in recs if rid not in seen]
    if not filtered:
        print("\nNo new recipes to recommend yet. Provide more feedback and try again.")
        return

    print("\nBased on your feedback, here are the next recipes to try:")
    for rank, (rid, score) in enumerate(filtered[: args.top_k], start=1):
        recipe_row = recipe_df.loc[recipe_df["recipe_id"] == rid].iloc[0]
        rating = recipe_row.get("rating", "N/A")
        print(f"{rank}. {recipe_row['recipe_name']} (pred {score:.3f}, rating {rating})")


def cli_build_dataset(args: argparse.Namespace) -> None:
    recipe_features = dict(np.load(RECIPE_FEATURES_PATH, allow_pickle=True))
    with open(USER_VECTORS_PATH, "rb") as f:
        payload = pickle.load(f)
    user_vectors = {uid: vec for uid, vec in zip(payload["user_ids"], payload["vectors"])}

    builder = PreferenceDatasetBuilder(recipe_features, user_vectors)
    features, labels = builder.build_pairs(
        interactions_csv=Path(args.interactions_csv),
        negative_sampling=args.negative_sampling,
    )
    ensure_artifact_dir()
    np.savez(DATA_SPLIT_PATH, features=features, labels=labels)
    print(f"Saved dataset with {len(labels)} pairs to {DATA_SPLIT_PATH}")


def cli_train_ncf(args: argparse.Namespace) -> None:
    device = "cuda" if args.use_cuda and torch.cuda.is_available() else "cpu"
    metrics = train_ncf(
        interactions_csv=Path(args.interactions_csv),
        embed_dim=args.embed_dim,
        hidden_dims=tuple(args.hidden_dims),
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=device,
    )
    ensure_artifact_dir()
    with open(NCF_METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"NCF model trained. Metrics: {metrics}")


def cli_train_model(args: argparse.Namespace) -> None:
    data = np.load(DATA_SPLIT_PATH)
    features, labels = data["features"], data["labels"]
    device = "cuda" if args.use_cuda and torch.cuda.is_available() else "cpu"
    model, metrics = train_preference_model(
        features,
        labels,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=device,
    )
    ensure_artifact_dir()
    torch.save(model.state_dict(), MODEL_PATH)
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Model trained and saved to {MODEL_PATH}")
    print(f"Metrics: {metrics}")


def cli_generate_recs(args: argparse.Namespace) -> None:
    recipe_features = dict(np.load(RECIPE_FEATURES_PATH, allow_pickle=True))
    with open(USER_VECTORS_PATH, "rb") as f:
        payload = pickle.load(f)
    user_vectors = {uid: vec for uid, vec in zip(payload["user_ids"], payload["vectors"])}

    feature_dim = payload["vectors"].shape[1] + recipe_features["feature_matrix"].shape[1]
    feature_model = PreferenceNet(feature_dim)
    device = "cuda" if args.use_cuda and torch.cuda.is_available() else "cpu"
    feature_model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    feature_model.to(device)

    feature_recs = recommend_with_feature_model(
        feature_model,
        user_vectors,
        recipe_features,
        top_k=args.top_k,
        device=device,
    )

    ncf_model, ncf_meta = load_ncf_components(device=device)
    combined_recs: Dict[str, List[Tuple[str, float]]] = {}
    for user_id in user_vectors.keys():
        if ncf_model is not None and ncf_meta is not None:
            interactions = ncf_meta.get("interaction_counts", {}).get(user_id, 0)
            if interactions >= args.ncf_threshold:
                ncf_output = recommend_with_ncf_model(
                    ncf_model,
                    ncf_meta,
                    user_id,
                    top_k=args.top_k,
                    device=device,
                )
                if ncf_output:
                    combined_recs[user_id] = ncf_output
                continue
        combined_recs[user_id] = feature_recs.get(user_id, [])

    ensure_artifact_dir()
    save_recommendations(Path(args.output_path), combined_recs)
    print(f"Saved recommendations to {args.output_path}")


def run_full_pipeline(config: Dict[str, object]) -> None:
    recipes_path = Path(config["recipes_csv"])
    users_path = Path(config["users_csv"])
    interactions_path = Path(config["interactions_csv"])
    missing = [str(p) for p in (recipes_path, users_path, interactions_path) if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Required data files not found: {', '.join(missing)}")

    recipe_args = SimpleNamespace(
        recipes_csv=str(recipes_path),
        max_tfidf_features=config["max_tfidf_features"],
        embedding_model=config["embedding_model"],
        no_sentence_embeddings=not config["use_sentence_embeddings"],
    )
    cli_build_recipe_features(recipe_args)

    user_args = SimpleNamespace(users_csv=str(users_path))
    cli_build_user_vectors(user_args)

    dataset_args = SimpleNamespace(
        interactions_csv=str(interactions_path),
        negative_sampling=config["negative_sampling"],
    )
    cli_build_dataset(dataset_args)

    train_args = SimpleNamespace(
        epochs=config["train_epochs"],
        batch_size=config["train_batch_size"],
        lr=config["train_lr"],
        use_cuda=config["use_cuda"],
    )
    cli_train_model(train_args)

    ncf_args = SimpleNamespace(
        interactions_csv=str(interactions_path),
        embed_dim=config["ncf_embed_dim"],
        hidden_dims=config["ncf_hidden_dims"],
        epochs=config["ncf_epochs"],
        batch_size=config["ncf_batch_size"],
        lr=config["ncf_lr"],
        use_cuda=config["use_cuda"],
    )
    cli_train_ncf(ncf_args)

    rec_args = SimpleNamespace(
        top_k=config["top_k"],
        use_cuda=config["use_cuda"],
        ncf_threshold=config["ncf_threshold"],
        output_path=config["output_path"],
    )
    cli_generate_recs(rec_args)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Recipe preference pipeline CLI")
    subparsers = parser.add_subparsers(dest="command")

    recipe_cmd = subparsers.add_parser("build-recipes", help="Create recipe feature matrix")
    recipe_cmd.add_argument("--recipes-csv", required=True)
    recipe_cmd.add_argument("--max-tfidf-features", type=int, default=1000)
    recipe_cmd.add_argument("--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2")
    recipe_cmd.add_argument("--no-sentence-embeddings", action="store_true")
    recipe_cmd.set_defaults(func=cli_build_recipe_features)

    user_cmd = subparsers.add_parser("build-users", help="Encode user profiles")
    user_cmd.add_argument("--users-csv", required=True)
    user_cmd.set_defaults(func=cli_build_user_vectors)

    dataset_cmd = subparsers.add_parser("build-dataset", help="Join interactions into model-ready pairs")
    dataset_cmd.add_argument("--interactions-csv", required=True)
    dataset_cmd.add_argument("--negative-sampling", type=int, default=1)
    dataset_cmd.set_defaults(func=cli_build_dataset)

    ncf_cmd = subparsers.add_parser("train-ncf", help="Train Neural CF recommender (NeuMF style)")
    ncf_cmd.add_argument("--interactions-csv", required=True)
    ncf_cmd.add_argument("--embed-dim", type=int, default=64)
    ncf_cmd.add_argument("--hidden-dims", nargs="+", type=int, default=[128, 64])
    ncf_cmd.add_argument("--epochs", type=int, default=10)
    ncf_cmd.add_argument("--batch-size", type=int, default=1024)
    ncf_cmd.add_argument("--lr", type=float, default=1e-3)
    ncf_cmd.add_argument("--use-cuda", action="store_true")
    ncf_cmd.set_defaults(func=cli_train_ncf)

    train_cmd = subparsers.add_parser("train-model", help="Train neural preference model")
    train_cmd.add_argument("--epochs", type=int, default=10)
    train_cmd.add_argument("--batch-size", type=int, default=256)
    train_cmd.add_argument("--lr", type=float, default=1e-3)
    train_cmd.add_argument("--use-cuda", action="store_true")
    train_cmd.set_defaults(func=cli_train_model)

    rec_cmd = subparsers.add_parser("generate-recs", help="Generate ranked recipes per user")
    rec_cmd.add_argument("--top-k", type=int, default=10)
    rec_cmd.add_argument("--use-cuda", action="store_true")
    rec_cmd.add_argument("--ncf-threshold", type=int, default=5, help="Minimum interactions to switch to NCF")
    rec_cmd.add_argument("--output-path", default=str(ARTIFACT_DIR / "recommendations.json"))
    rec_cmd.set_defaults(func=cli_generate_recs)

    demo_cmd = subparsers.add_parser("interactive-demo", help="Collect live user feedback and personalize recommendations")
    demo_cmd.add_argument("--recipes-csv", default="recipes.csv")
    demo_cmd.add_argument("--initial-count", type=int, default=5)
    demo_cmd.add_argument("--min-interactions", type=int, default=4)
    demo_cmd.add_argument("--max-interactions", type=int, default=10)
    demo_cmd.add_argument("--top-k", type=int, default=5)
    demo_cmd.add_argument("--user-id", default="demo_user")
    demo_cmd.add_argument("--diet-type", default="omnivore")
    demo_cmd.add_argument("--fav-cuisine", default="italian")
    demo_cmd.add_argument("--skill-level", default="intermediate")
    demo_cmd.add_argument("--max-time-minutes", type=int, default=45)
    demo_cmd.add_argument("--servings-preference", type=int, default=4)
    demo_cmd.add_argument("--spice-tolerance", type=int, default=5)
    demo_cmd.add_argument("--random-seed", type=int, default=42)
    demo_cmd.add_argument("--max-tfidf-features", type=int, default=1000)
    demo_cmd.add_argument("--ncf-embed-dim", type=int, default=32)
    demo_cmd.add_argument("--ncf-epochs", type=int, default=50)
    demo_cmd.add_argument("--ncf-batch-size", type=int, default=16)
    demo_cmd.add_argument("--ncf-lr", type=float, default=5e-3)
    demo_cmd.add_argument("--use-cuda", action="store_true")
    demo_cmd.set_defaults(func=cli_interactive_demo)

    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    if hasattr(args, "func"):
        args.func(args)
    else:
        print("No command supplied; running full pipeline with default configuration.")
        run_full_pipeline(DEFAULT_PIPELINE_CONFIG)


if __name__ == "__main__":
    main()
