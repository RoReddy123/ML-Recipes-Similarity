# Recipe Recommendation System

A machine learning-based recipe recommendation system that uses unsupervised K-Means clustering to group similar recipes and find the top k most similar recipes based on user input.

## Features

- **Unsupervised Learning**: Uses K-Means clustering to automatically group recipes into similar clusters
- **Feature Extraction**: Combines TF-IDF vectorization of ingredients with numeric features (servings, rating, cooking time)
- **Smart Search**: First finds the most similar cluster, then identifies the top k most similar recipes within that cluster
- **Cluster Summaries**: Automatically surfaces dominant ingredient/category keywords so each cluster explains itself
- **Flexible Input**: Accepts either ingredient lists or recipe names as input

## Installation

1. Install required dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Basic Usage

```python
from recipe_recommender import RecipeRecommender

# Initialize the recommender
recommender = RecipeRecommender(n_clusters=50, random_state=42)

# Load and preprocess data
recommender.load_and_preprocess_data('recipes.csv')

# Train the clustering model
recommender.train_clusters()

# Find similar recipes based on user input (ingredients)
user_input = "chicken, tomatoes, onions, garlic, curry powder"
similar_recipes = recommender.find_similar_recipes(user_input, k=5)
print(similar_recipes)

# Find similar recipes based on recipe name
similar_recipes = recommender.find_similar_by_recipe_name("Chicken Curry", k=5)
print(similar_recipes)
```

### Running the Example

```bash
python recipe_recommender.py
```

This will:
1. Load the recipes from `recipes.csv`
2. Train the K-Means clustering model
3. Demonstrate finding similar recipes based on user input
4. Demonstrate finding similar recipes based on recipe name
5. Save the trained model to `recipe_recommender_model.pkl`

### Loading a Saved Model

```python
recommender = RecipeRecommender()
recommender.load_model('recipe_recommender_model.pkl')

# Now you can use it without retraining
similar_recipes = recommender.find_similar_recipes("chicken, rice, vegetables", k=5)
```

## How It Works

1. **Data Preprocessing**: 
   - Cleans and normalizes ingredient text
   - Extracts numeric features (servings, rating, cooking time)

2. **Feature Engineering**:
   - Uses TF-IDF vectorization to convert ingredient text into numerical features
   - Combines with numeric features and scales them

3. **Clustering**:
   - Applies K-Means clustering to group similar recipes
   - Each recipe is assigned to a cluster
   - Each cluster reports its dominant descriptor (highest-weight ingredient keyword that best represents the members)

4. **Recommendation**:
   - For user input, finds the closest cluster
   - Calculates cosine similarity with all recipes in that cluster
   - Returns the top k most similar recipes

## Parameters

- `n_clusters`: Number of clusters for K-Means (default: 50)
- `k`: Number of similar recipes to return (default: 5)
- `use_cluster`: If True, searches within the closest cluster first (default: True)

## Output

The recommendation function returns a DataFrame with:
- `recipe_name`: Name of the recipe
- `ingredients`: List of ingredients
- `similarity_score`: Cosine similarity score (0-1, higher is more similar)
- `cluster`: Cluster ID the recipe belongs to
- `rating`: Recipe rating (if available)
- `url`: Recipe URL (if available)

