"""
Recipe Recommendation System using K-Means Clustering

This module implements an unsupervised learning approach to group recipes
and find similar recipes based on user input.
"""

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
import pickle
import re
from typing import List, Tuple, Optional

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None  # Optional dependency loaded lazily


class RecipeRecommender:
    """
    A recipe recommendation system that uses K-Means clustering to group
    similar recipes and finds the top k most similar recipes to user input.
    """
    
    def __init__(
        self,
        n_clusters: Optional[int] = None,
        random_state: int = 42,
        use_sentence_embeddings: bool = True,
        embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        auto_cluster_range: Tuple[int, int, int] = (10, 80, 10),
        auto_cluster_sample: int = 2000
    ):
        """
        Initialize the Recipe Recommender.
        
        Args:
            n_clusters: Number of clusters for K-Means. If None, the model
                automatically determines the best number using silhouette scores.
            random_state: Random state for reproducibility (default: 42)
        """
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.kmeans = None
        self.tfidf_vectorizer = None
        self.tfidf_feature_count = 0
        self.scaler = StandardScaler()
        self.tfidf_matrix = None
        self.embedding_matrix = None
        self.embedding_feature_count = 0
        self.numeric_feature_names = []
        self.numeric_feature_means = {}
        self.recipes_df = None
        self.feature_matrix = None
        self.cluster_labels = None
        self.use_sentence_embeddings = use_sentence_embeddings
        self.embedding_model_name = embedding_model_name
        self.embedding_model = None
        self.auto_cluster_range = auto_cluster_range
        self.auto_cluster_sample = auto_cluster_sample
        
    def preprocess_ingredients(self, ingredients_text: str) -> str:
        """
        Preprocess ingredients text by cleaning and normalizing.
        
        Args:
            ingredients_text: Raw ingredients string
            
        Returns:
            Cleaned ingredients string
        """
        if pd.isna(ingredients_text):
            return ""
        
        # Convert to lowercase so downstream vectorization treats tokens deterministically
        text = str(ingredients_text).lower()
        
        # Remove punctuation while retaining separators that describe multi-word ingredients
        text = re.sub(r'[^\w\s,]', ' ', text)
        
        # Canonicalize whitespace to avoid generating duplicate n-grams later
        text = ' '.join(text.split())
        
        return text
    
    def extract_numeric_features(self, df: pd.DataFrame) -> Tuple[np.ndarray, List[str]]:
        """
        Extract numeric features from recipe data.
        
        Args:
            df: DataFrame with recipe data
            
        Returns:
            Array of numeric features
        """
        features = []
        feature_names = []
        
        # Servings controls recipe scale; coerce strings such as "4 to 6" into floats
        servings = pd.to_numeric(df['servings'], errors='coerce').fillna(4)
        features.append(servings.values)
        feature_names.append('servings')
        
        # Ratings are often string encoded (e.g., "4.5"); convert and backfill with 0 for unrated items
        if 'rating' in df.columns:
            rating = pd.to_numeric(df['rating'], errors='coerce').fillna(0)
            features.append(rating.values)
            feature_names.append('rating')
        
        # Parse time expressions such as "1 hrs 30 mins" into minute granularity
        def parse_time(time_str):
            if pd.isna(time_str):
                return 0
            time_str = str(time_str).lower()
            hours = re.findall(r'(\d+)\s*h', time_str)
            mins = re.findall(r'(\d+)\s*m', time_str)
            total_mins = 0
            if hours:
                total_mins += int(hours[0]) * 60
            if mins:
                total_mins += int(mins[0])
            return total_mins if total_mins > 0 else 0
        
        if 'total_time' in df.columns:
            total_time = df['total_time'].apply(parse_time)
            features.append(total_time.values)
            feature_names.append('total_time_minutes')

        if features:
            return np.column_stack(features), feature_names
        return np.array([]).reshape(len(df), 0), []

    def _ensure_embedding_model(self):
        """
        Lazily load the sentence-transformer model only when embeddings are enabled.
        """
        if not self.use_sentence_embeddings:
            return None
        if SentenceTransformer is None:
            print("sentence-transformers is not installed. Disabling embedding features.")
            self.use_sentence_embeddings = False
            return None
        if self.embedding_model is None:
            print(f"Loading sentence embedding model: {self.embedding_model_name}")
            self.embedding_model = SentenceTransformer(self.embedding_model_name)
        return self.embedding_model

    def _build_embedding_corpus(self, df: pd.DataFrame) -> List[str]:
        """
        Construct combined text snippets (title + ingredients + directions) for embeddings.
        """
        combined = []
        cols = ["recipe_name", "ingredients", "directions"]
        for _, row in df[cols].fillna("").iterrows():
            combined.append(" [SEP] ".join(str(row[col]) for col in cols))
        return combined

    def _auto_determine_clusters(self):
        """
        Use silhouette score (primary) and inertia (secondary) to pick a cluster count.
        """
        start, stop, step = self.auto_cluster_range
        candidate_ks = list(range(start, stop + 1, step))
        candidate_ks = [k for k in candidate_ks if k < len(self.feature_matrix)]
        if not candidate_ks:
            candidate_ks = [min(10, len(self.feature_matrix) - 1)]

        sample_size = min(self.auto_cluster_sample, len(self.feature_matrix))
        if sample_size < len(self.feature_matrix):
            sample_idx = np.random.RandomState(self.random_state).choice(
                len(self.feature_matrix), sample_size, replace=False
            )
            sample_matrix = self.feature_matrix[sample_idx]
        else:
            sample_matrix = self.feature_matrix

        print(f"Auto-selecting number of clusters using silhouette scores over {candidate_ks}...")
        best_k = candidate_ks[0]
        best_score = -1
        best_inertia = None

        for k in candidate_ks:
            km = KMeans(
                n_clusters=k,
                random_state=self.random_state,
                n_init=10,
                max_iter=300
            )
            labels = km.fit_predict(sample_matrix)
            if len(set(labels)) == 1:
                continue
            from sklearn.metrics import silhouette_score

            score = silhouette_score(sample_matrix, labels)
            inertia = km.inertia_
            print(f"k={k}: silhouette={score:.4f}, inertia={inertia:.2f}")
            if score > best_score or (np.isclose(score, best_score) and (best_inertia is None or inertia < best_inertia)):
                best_score = score
                best_k = k
                best_inertia = inertia

        print(f"Selected k={best_k} based on silhouette optimization.")
        self.n_clusters = best_k
    
    def load_and_preprocess_data(self, csv_path: str):
        """
        Load recipes from CSV and preprocess the data.
        
        Args:
            csv_path: Path to the recipes CSV file
        """
        print(f"Loading recipes from {csv_path}...")
        self.recipes_df = pd.read_csv(csv_path)
        print(f"Loaded {len(self.recipes_df)} recipes")
        
        # Normalize ingredient strings so that TF-IDF builds a consistent vocabulary
        print("Preprocessing ingredients...")
        self.recipes_df['processed_ingredients'] = self.recipes_df['ingredients'].apply(
            self.preprocess_ingredients
        )
        
        # Build an n-gram TF-IDF matrix to capture both single ingredients and short phrases
        print("Creating TF-IDF vectors for ingredients...")
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=500,
            min_df=2,
            max_df=0.8,
            ngram_range=(1, 2),
            stop_words='english'
        )
        
        tfidf_matrix = self.tfidf_vectorizer.fit_transform(
            self.recipes_df['processed_ingredients']
        )
        self.tfidf_matrix = tfidf_matrix
        self.tfidf_feature_count = tfidf_matrix.shape[1]
        
        # Extract numeric features
        print("Extracting numeric features...")
        numeric_features, numeric_feature_names = self.extract_numeric_features(self.recipes_df)
        self.numeric_feature_names = numeric_feature_names
        if numeric_features.size > 0:
            means = numeric_features.mean(axis=0)
            self.numeric_feature_means = {
                name: float(value) for name, value in zip(numeric_feature_names, means)
            }
            numeric_features_scaled = self.scaler.fit_transform(numeric_features)
        else:
            self.numeric_feature_means = {}
            numeric_features_scaled = np.empty((len(self.recipes_df), 0))

        # Dense semantic embeddings complement sparse TF-IDF statistics
        self.embedding_matrix = None
        self.embedding_feature_count = 0
        if self.use_sentence_embeddings:
            model = self._ensure_embedding_model()
            if model is not None:
                corpus = self._build_embedding_corpus(self.recipes_df)
                print("Encoding sentence embeddings (may take a moment)...")
                embeddings = model.encode(corpus, batch_size=64, show_progress_bar=True)
                self.embedding_matrix = np.asarray(embeddings, dtype=np.float32)
                self.embedding_feature_count = self.embedding_matrix.shape[1]
            else:
                print("Proceeding without sentence embeddings.")

        # Combine lexical TF-IDF, embeddings, and numeric blocks into one matrix
        feature_blocks = [tfidf_matrix.toarray()]
        if self.embedding_matrix is not None:
            feature_blocks.append(self.embedding_matrix)
        if numeric_features_scaled.size > 0:
            feature_blocks.append(numeric_features_scaled)

        self.feature_matrix = np.hstack(feature_blocks)
        
        print(f"Feature matrix shape: {self.feature_matrix.shape}")
        if self.n_clusters is None:
            self._auto_determine_clusters()
    
    def train_clusters(self):
        """
        Train K-Means clustering model on the recipe features.
        """
        if self.feature_matrix is None:
            raise ValueError("Data must be loaded and preprocessed first. Call load_and_preprocess_data()")
        
        print(f"Training K-Means with {self.n_clusters} clusters...")
        # Use multiple random initializations (n_init) to reduce the chance of poor local minima
        self.kmeans = KMeans(
            n_clusters=self.n_clusters,
            random_state=self.random_state,
            n_init=10,
            max_iter=300
        )
        
        self.cluster_labels = self.kmeans.fit_predict(self.feature_matrix)
        self.recipes_df['cluster'] = self.cluster_labels
        
        print(f"Clustering complete. Cluster distribution:")
        cluster_counts = pd.Series(self.cluster_labels).value_counts().sort_index()
        print(cluster_counts.head(10))
    
    def find_similar_recipes(
        self,
        user_input: str,
        k: int = 5,
        use_cluster: bool = True,
        exclude_recipe_names: list = None
    ) -> pd.DataFrame:
        """
        Find the top k most similar recipes to user input.
        
        Args:
            user_input: User's recipe input (ingredients or recipe name)
            k: Number of similar recipes to return
            use_cluster: If True, first find the closest cluster, then find similar recipes
                        within that cluster. If False, search all recipes.
            exclude_recipe_names: List of recipe names to exclude from results (default: None)
        
        Returns:
            DataFrame with top k similar recipes (no duplicates)
        """
        if self.kmeans is None or self.tfidf_vectorizer is None:
            raise ValueError("Model must be trained first. Call train_clusters()")
        
        # Preprocess user input using the exact same normalization pipeline as the training data
        processed_input = self.preprocess_ingredients(user_input)
        
        # Vectorize the input text in the trained TF-IDF space to enable cosine similarity
        user_tfidf = self.tfidf_vectorizer.transform([processed_input]).toarray()
        
        # Craft a default numeric profile so cosine similarity accounts for numeric dimensions
        if self.numeric_feature_names:
            default_map = {
                'servings': 4,
                'rating': 0,
                'total_time_minutes': 0
            }
            default_values = [default_map.get(name, 0) for name in self.numeric_feature_names]
            default_numeric = np.array([default_values])
            user_numeric_scaled = self.scaler.transform(default_numeric)
        else:
            user_numeric_scaled = np.empty((1, 0))

        # Sentence-level embedding of the query (if the model was enabled/trained)
        if self.use_sentence_embeddings and self.embedding_matrix is not None:
            model = self._ensure_embedding_model()
            if model is not None:
                user_embedding = model.encode([user_input], show_progress_bar=False)
                user_embedding = np.asarray(user_embedding, dtype=np.float32)
            else:
                user_embedding = np.empty((1, 0))
        else:
            user_embedding = np.empty((1, 0))

        user_features = np.hstack([block for block in (user_tfidf, user_embedding, user_numeric_scaled) if block.size > 0])
        
        # exclude known recipes so recommendations don't echo the seed item
        if exclude_recipe_names:
            exclude_mask = self.recipes_df['recipe_name'].isin(exclude_recipe_names)
        else:
            exclude_mask = pd.Series([False] * len(self.recipes_df), index=self.recipes_df.index)
        
        if use_cluster:
            # Find the closest cluster
            user_cluster = self.kmeans.predict(user_features.reshape(1, -1))[0]
            print(f"User input belongs to cluster {user_cluster}")
            
            # Filter recipes in the same cluster (excluding matching recipes)
            cluster_recipes = self.recipes_df[
                (self.recipes_df['cluster'] == user_cluster) & (~exclude_mask)
            ].copy()
            cluster_indices = cluster_recipes.index.values
            
            if len(cluster_recipes) == 0:
                print("No recipes found in the same cluster. Searching all recipes...")
                cluster_recipes = self.recipes_df[~exclude_mask].copy()
                cluster_indices = cluster_recipes.index.values
            else:
                print(f"Found {len(cluster_recipes)} recipes in cluster {user_cluster}")
        else:
            # Search all recipes (excluding matching recipes)
            cluster_recipes = self.recipes_df[~exclude_mask].copy()
            cluster_indices = cluster_recipes.index.values
        
        # Calculate cosine similarity with recipes in the cluster
        cluster_features = self.feature_matrix[cluster_indices]
        similarities = cosine_similarity(user_features, cluster_features)[0]
        
        # Get top k indices
        top_k_indices = np.argsort(similarities)[::-1][:k * 2]  # Get more to account for duplicates
        top_k_similarities = similarities[top_k_indices]
        
        # Get top k recipes
        top_k_recipes = cluster_recipes.iloc[top_k_indices].copy()
        top_k_recipes['similarity_score'] = top_k_similarities
        
        # Remove duplicates by recipe name (keep first occurrence with highest similarity)
        top_k_recipes = top_k_recipes.drop_duplicates(subset=['recipe_name'], keep='first')
        
        # Take only top k unique recipes
        top_k_recipes = top_k_recipes.head(k)
        
        # Select relevant columns for output
        output_columns = ['recipe_name', 'ingredients', 'similarity_score', 'cluster']
        if 'rating' in top_k_recipes.columns:
            output_columns.insert(-1, 'rating')
        if 'url' in top_k_recipes.columns:
            output_columns.insert(-1, 'url')
        
        return top_k_recipes[output_columns].reset_index(drop=True)
    
    def find_similar_by_recipe_name(self, recipe_name: str, k: int = 5) -> pd.DataFrame:
        """
        Find similar recipes based on a recipe name from the dataset.
        
        Args:
            recipe_name: Name of the recipe to find similar recipes for
            k: Number of similar recipes to return
        
        Returns:
            DataFrame with top k similar recipes (excluding the input recipe)
        """
        if self.kmeans is None:
            raise ValueError("Model must be trained first. Call train_clusters()")
        
        # Find the recipe in the dataset
        recipe_match = self.recipes_df[
            self.recipes_df['recipe_name'].str.contains(recipe_name, case=False, na=False)
        ]
        
        if len(recipe_match) == 0:
            raise ValueError(f"Recipe '{recipe_name}' not found in dataset")
        
        # Use the first match for getting cluster info
        recipe_idx = recipe_match.index[0]
        recipe_row = recipe_match.iloc[0]
        
        # Get ALL indices that match the recipe name (to exclude all duplicates)
        matching_indices = set(recipe_match.index)
        
        # Get the cluster of this recipe
        recipe_cluster = recipe_row['cluster']
        print(f"Recipe '{recipe_row['recipe_name']}' belongs to cluster {recipe_cluster}")
        
        # Get recipes in the same cluster (excluding ALL matching recipes)
        cluster_recipes = self.recipes_df[
            (self.recipes_df['cluster'] == recipe_cluster) & 
            (~self.recipes_df.index.isin(matching_indices))
        ].copy()
        
        if len(cluster_recipes) == 0:
            print("No other recipes found in the same cluster. Searching all recipes...")
            cluster_recipes = self.recipes_df[~self.recipes_df.index.isin(matching_indices)].copy()
        
        # Calculate similarity using the first matching recipe
        recipe_features = self.feature_matrix[recipe_idx:recipe_idx+1]
        cluster_indices = cluster_recipes.index.values
        cluster_features = self.feature_matrix[cluster_indices]
        
        similarities = cosine_similarity(recipe_features, cluster_features)[0]
        
        # Get top k indices
        top_k_indices = np.argsort(similarities)[::-1][:k]
        top_k_similarities = similarities[top_k_indices]
        
        # Get top k recipes
        top_k_recipes = cluster_recipes.iloc[top_k_indices].copy()
        top_k_recipes['similarity_score'] = top_k_similarities
        
        # Remove duplicates by recipe name (keep first occurrence with highest similarity)
        top_k_recipes = top_k_recipes.drop_duplicates(subset=['recipe_name'], keep='first')
        
        # If we removed duplicates and have fewer than k, get more
        if len(top_k_recipes) < k:
            # Get more candidates excluding already selected ones
            remaining_indices = [i for i in range(len(similarities)) if i not in top_k_indices]
            if remaining_indices:
                remaining_similarities = similarities[remaining_indices]
                remaining_top_indices = np.argsort(remaining_similarities)[::-1][:k - len(top_k_recipes)]
                additional_indices = [remaining_indices[i] for i in remaining_top_indices]
                additional_recipes = cluster_recipes.iloc[additional_indices].copy()
                additional_recipes['similarity_score'] = remaining_similarities[remaining_top_indices]
                # Remove duplicates again
                additional_recipes = additional_recipes[~additional_recipes['recipe_name'].isin(top_k_recipes['recipe_name'])]
                top_k_recipes = pd.concat([top_k_recipes, additional_recipes]).head(k)
        
        # Select relevant columns
        output_columns = ['recipe_name', 'ingredients', 'similarity_score', 'cluster']
        if 'rating' in top_k_recipes.columns:
            output_columns.insert(-1, 'rating')
        if 'url' in top_k_recipes.columns:
            output_columns.insert(-1, 'url')
        
        return top_k_recipes[output_columns].reset_index(drop=True)
    
    def save_model(self, filepath: str):
        """
        Save the trained model to disk.
        
        Args:
            filepath: Path to save the model
        """
        model_data = {
            'kmeans': self.kmeans,
            'tfidf_vectorizer': self.tfidf_vectorizer,
            'scaler': self.scaler,
            'recipes_df': self.recipes_df,
            'feature_matrix': self.feature_matrix,
            'cluster_labels': self.cluster_labels,
            'n_clusters': self.n_clusters,
            'tfidf_feature_count': self.tfidf_feature_count,
            'numeric_feature_names': self.numeric_feature_names,
            'numeric_feature_means': self.numeric_feature_means
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """
        Load a trained model from disk.
        
        Args:
            filepath: Path to the saved model
        """
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.kmeans = model_data['kmeans']
        self.tfidf_vectorizer = model_data['tfidf_vectorizer']
        self.scaler = model_data['scaler']
        self.recipes_df = model_data['recipes_df']
        self.feature_matrix = model_data['feature_matrix']
        self.cluster_labels = model_data['cluster_labels']
        self.n_clusters = model_data['n_clusters']
        self.tfidf_feature_count = model_data.get('tfidf_feature_count', self.feature_matrix.shape[1])
        self.numeric_feature_names = model_data.get('numeric_feature_names', [])
        self.numeric_feature_means = model_data.get('numeric_feature_means', {})
        
        print(f"Model loaded from {filepath}")

    def describe_clusters(self, top_terms: int = 5, top_recipes: int = 3):
        """
        Print summary information for each cluster.

        Args:
            top_terms: Number of top ingredient keywords to display
            top_recipes: Number of sample recipes to display
        """
        if self.kmeans is None or self.recipes_df is None:
            raise ValueError("Model must be trained before describing clusters.")

        feature_names = self.tfidf_vectorizer.get_feature_names_out()
        numeric_scale = getattr(self.scaler, 'scale_', None)
        numeric_mean = getattr(self.scaler, 'mean_', None)

        print("\n" + "=" * 80)
        print("Cluster Summaries")
        print("=" * 80)

        for cluster_id in range(self.n_clusters):
            cluster_recipes = self.recipes_df[self.recipes_df['cluster'] == cluster_id]
            if cluster_recipes.empty:
                continue

            centroid = self.kmeans.cluster_centers_[cluster_id]
            tfidf_weights = centroid[:self.tfidf_feature_count]
            top_indices = tfidf_weights.argsort()[::-1][:top_terms]
            keywords = [feature_names[i] for i in top_indices if tfidf_weights[i] > 0]

            numeric_summary = {}
            if self.numeric_feature_names and numeric_scale is not None and numeric_mean is not None:
                numeric_centroid = centroid[self.tfidf_feature_count:self.tfidf_feature_count + len(self.numeric_feature_names)]
                original_values = (numeric_centroid * numeric_scale[:len(self.numeric_feature_names)]) + numeric_mean[:len(self.numeric_feature_names)]
                numeric_summary = {
                    name: round(value, 2)
                    for name, value in zip(self.numeric_feature_names, original_values)
                }

            sample_recipes = cluster_recipes['recipe_name'].head(top_recipes).tolist()

            if keywords:
                descriptor_keywords = keywords[:3]
                descriptor_text = ", ".join(descriptor_keywords)
            else:
                descriptor_text = "mixed profile"
            print(f"\nCluster {cluster_id}: {len(cluster_recipes)} recipes (dominant feature: {descriptor_text})")
            if keywords:
                print(f"  Keywords: {', '.join(keywords)}")
            if numeric_summary:
                numeric_parts = [f"{name}: {value}" for name, value in numeric_summary.items()]
                print(f"  Numeric profile: {', '.join(numeric_parts)}")
            if sample_recipes:
                print(f"  Sample recipes: {', '.join(sample_recipes)}")


def main():
    """
    Interactive usage of the Recipe Recommender.
    """
    import sys
    
    # Initialize the recommender (auto-select number of clusters by default)
    recommender = RecipeRecommender(n_clusters=None, random_state=42)
    
    # Load and preprocess data
    recommender.load_and_preprocess_data('recipes.csv')
    
    # Train the clustering model
    recommender.train_clusters()

    # Describe the clusters
    recommender.describe_clusters()
    
    # Save the model
    recommender.save_model('recipe_recommender_model.pkl')
    
    print("\n" + "="*80)
    print("Recipe Recommendation System Ready!")
    print("="*80)
    
    # Interactive mode
    while True:
        print("\nOptions:")
        print("1. Find similar recipes (enter any recipe, ingredients, or description)")
        print("2. Exit")
        
        choice = input("\nEnter your choice (1/2): ").strip()
        
        if choice == "1":
            print("\n" + "-"*80)
            user_input = input("Enter recipe name, ingredients, or description: ").strip()
            if not user_input:
                print("No input provided. Please try again.")
                continue
            
            try:
                k = int(input("How many similar recipes to find? (default: 5): ").strip() or "5")
            except ValueError:
                k = 5
            
            # First, try to find if the recipe exists in the dataset
            recipe_match = recommender.recipes_df[
                recommender.recipes_df['recipe_name'].str.contains(user_input, case=False, na=False)
            ]
            
            if len(recipe_match) > 0:
                # Recipe found in dataset - use full recipe data for better matching
                matched_recipe_name = recipe_match.iloc[0]['recipe_name']
                print(f"\n✓ Found recipe '{matched_recipe_name}' in dataset. Using full recipe data for better matching...")
                try:
                    similar_recipes = recommender.find_similar_by_recipe_name(user_input, k=k)
                    print("\nResults:")
                    print(similar_recipes[['recipe_name', 'similarity_score', 'cluster']].to_string())
                except Exception as e:
                    # Fallback to text-based matching if something goes wrong
                    print(f"Note: {e}. Using text-based matching instead...")
                    # Exclude matching recipes from results
                    exclude_names = recipe_match['recipe_name'].unique().tolist()
                    similar_recipes = recommender.find_similar_recipes(user_input, k=k, exclude_recipe_names=exclude_names)
                    print("\nResults:")
                    print(similar_recipes[['recipe_name', 'similarity_score', 'cluster']].to_string())
            else:
                # Recipe not in dataset - use input text to find similar recipes
                print(f"\nRecipe not found in dataset. Matching based on your input text...")
                # Still try to exclude if input might match recipe names
                potential_matches = recommender.recipes_df[
                    recommender.recipes_df['recipe_name'].str.contains(user_input, case=False, na=False)
                ]
                exclude_names = potential_matches['recipe_name'].unique().tolist() if len(potential_matches) > 0 else None
                similar_recipes = recommender.find_similar_recipes(user_input, k=k, exclude_recipe_names=exclude_names)
                print("\nResults:")
                print(similar_recipes[['recipe_name', 'similarity_score', 'cluster']].to_string())
        
        elif choice == "2":
            print("\nExiting...")
            break
        
        else:
            print("Invalid choice. Please enter 1 or 2.")


if __name__ == "__main__":
    main()