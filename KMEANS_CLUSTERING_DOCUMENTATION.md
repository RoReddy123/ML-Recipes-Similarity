# K-Means Clustering Recipe Recommendation System - Documentation

## Table of Contents
1. [Overview](#overview)
2. [What is K-Means Clustering?](#what-is-k-means-clustering)
3. [System Architecture](#system-architecture)
4. [Data Preprocessing Pipeline](#data-preprocessing-pipeline)
5. [Feature Engineering](#feature-engineering)
6. [Clustering Process](#clustering-process)
7. [Recommendation Workflow](#recommendation-workflow)
8. [Key Components](#key-components)
9. [Usage Guide](#usage-guide)
10. [Model Persistence](#model-persistence)

---

## Overview

The `K-means-Clustering.py` file implements an **unsupervised learning** recipe recommendation system that groups similar recipes together using K-Means clustering. Unlike supervised learning models that require labeled training data (like user ratings), this system discovers patterns in recipe data automatically by finding natural groupings based on ingredient similarity, cooking characteristics, and other features.

### Key Characteristics
- **Unsupervised Learning**: No need for user interaction history or ratings
- **Content-Based**: Recommendations based on recipe characteristics (ingredients, cooking time, etc.)
- **Automatic Cluster Detection**: Can automatically determine optimal number of clusters
- **Multi-Modal Features**: Combines text (ingredients), semantic embeddings, and numeric features

---

## What is K-Means Clustering?

K-Means is an unsupervised machine learning algorithm that partitions data into **K** distinct groups (clusters) based on similarity. The algorithm works by:

1. **Initialization**: Randomly placing K cluster centers (centroids) in the feature space
2. **Assignment**: Assigning each data point to the nearest centroid
3. **Update**: Recalculating centroids as the mean of all points in each cluster
4. **Iteration**: Repeating steps 2-3 until centroids stabilize

### Mathematical Foundation

For a dataset with N recipes and K clusters:
- Each recipe is represented as a feature vector: **x** = [x₁, x₂, ..., xₙ]
- Each cluster has a centroid: **μ** = [μ₁, μ₂, ..., μₙ]
- The algorithm minimizes the **within-cluster sum of squares (WCSS)**:

```
WCSS = Σᵢ₌₁ᵏ Σⱼ∈Cᵢ ||xⱼ - μᵢ||²
```

Where:
- Cᵢ = set of recipes in cluster i
- μᵢ = centroid of cluster i
- ||xⱼ - μᵢ||² = squared Euclidean distance

### Why K-Means for Recipes?

- **Natural Groupings**: Recipes naturally form clusters (e.g., Italian pasta dishes, Asian stir-fries, desserts)
- **Scalability**: Efficient for large recipe databases
- **Interpretability**: Clusters can be described by their dominant ingredients/characteristics
- **Cold Start**: Works even for new users with no interaction history

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Recipe Data (CSV)                         │
│  - Recipe names, ingredients, directions                     │
│  - Numeric features (servings, ratings, time)               │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│              Data Preprocessing Pipeline                     │
│  1. Text cleaning (lowercase, punctuation removal)          │
│  2. TF-IDF vectorization (ingredient n-grams)               │
│  3. Sentence embeddings (optional semantic features)        │
│  4. Numeric feature extraction & scaling                     │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│              Feature Matrix Construction                     │
│  [TF-IDF features | Embeddings | Numeric features]         │
│  Each recipe → Fixed-length feature vector                   │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│              K-Means Clustering                             │
│  - Auto-determine optimal K (if not specified)              │
│  - Assign recipes to clusters                                │
│  - Calculate cluster centroids                               │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│              Recommendation Engine                           │
│  - User query → Feature vector                              │
│  - Find nearest cluster                                      │
│  - Rank recipes by cosine similarity                        │
│  - Return top-K recommendations                              │
└─────────────────────────────────────────────────────────────┘
```

---

## Data Preprocessing Pipeline

### 1. Text Preprocessing (`preprocess_ingredients`)

**Purpose**: Normalize ingredient text for consistent vectorization

**Steps**:
- Convert to lowercase
- Remove punctuation (except commas for multi-word ingredients)
- Normalize whitespace

**Example**:
```
Input:  "3 tablespoons Butter, 2 pounds Granny Smith apples"
Output: "3 tablespoons butter 2 pounds granny smith apples"
```

### 2. TF-IDF Vectorization

**TF-IDF** (Term Frequency-Inverse Document Frequency) converts text into numerical vectors that capture:
- **Term Frequency (TF)**: How often an ingredient appears in a recipe
- **Inverse Document Frequency (IDF)**: How rare/common an ingredient is across all recipes

**Configuration**:
- `max_features=500`: Limit vocabulary to top 500 ingredient terms
- `ngram_range=(1, 2)`: Capture single words and 2-word phrases (e.g., "olive oil")
- `min_df=2`: Ignore ingredients appearing in < 2 recipes
- `max_df=0.8`: Ignore ingredients appearing in > 80% of recipes (too common)

**Why TF-IDF?**
- Common ingredients (salt, pepper) get lower weights
- Distinctive ingredients (truffle oil, saffron) get higher weights
- Captures ingredient importance, not just presence

### 3. Sentence Embeddings (Optional)

**Purpose**: Capture semantic meaning beyond word matching

**Model**: `sentence-transformers/all-MiniLM-L6-v2`
- Encodes recipe name + ingredients + directions into dense 384-dimensional vectors
- Understands semantic relationships (e.g., "chicken" and "poultry" are similar)

**Example**:
```
Input: "Chicken Parmesan [SEP] chicken, breadcrumbs, cheese [SEP] ..."
Output: [0.23, -0.15, 0.67, ..., 0.12] (384 dimensions)
```

### 4. Numeric Feature Extraction

Extracts and normalizes:
- **Servings**: Recipe scale (e.g., 4, 6, 8)
- **Rating**: User ratings (0-5 scale)
- **Total Time**: Parsed from strings like "1 hrs 30 mins" → 90 minutes

**Scaling**: StandardScaler normalizes features to mean=0, std=1 for fair distance calculations

---

## Feature Engineering

The system combines three types of features into a single feature matrix:

### Feature Matrix Structure

```
Recipe Feature Vector = [TF-IDF | Embeddings | Numeric]
                       [500 dim] [384 dim]   [3 dim]
                       = 887 total dimensions
```

### Why Combine Features?

1. **TF-IDF**: Captures explicit ingredient mentions (lexical matching)
2. **Embeddings**: Captures semantic similarity (conceptual matching)
3. **Numeric**: Captures cooking characteristics (practical matching)

**Example**: Two recipes might have:
- Different ingredient words (TF-IDF differs)
- Similar cooking style (embeddings similar)
- Similar prep time (numeric similar)
→ Combined similarity captures all aspects

---

## Clustering Process

### Automatic Cluster Selection

If `n_clusters=None`, the system uses **silhouette analysis** to find optimal K:

1. **Candidate Range**: Tests K values from 10 to 80 (step 10)
2. **Sampling**: Uses up to 2000 recipes for faster evaluation
3. **Metrics**:
   - **Silhouette Score**: Measures how well-separated clusters are
     - Range: -1 to +1
     - Higher = better separation
   - **Inertia**: Within-cluster sum of squares (lower = tighter clusters)
4. **Selection**: Chooses K with highest silhouette score

### Training Process

```python
kmeans = KMeans(
    n_clusters=self.n_clusters,  # Optimal K from auto-selection
    random_state=42,              # Reproducibility
    n_init=10,                    # 10 random initializations
    max_iter=300                   # Max iterations per run
)
```

**Why n_init=10?**
- K-Means can get stuck in local minima
- Multiple random starts → best result selected

### Cluster Assignment

After training:
- Each recipe gets assigned to one cluster (0 to K-1)
- Cluster labels stored in `recipes_df['cluster']`
- Centroids represent "average recipe" in each cluster

---

## Recommendation Workflow

### Step 1: User Query Processing

User provides: recipe name, ingredients, or description

**Processing**:
1. Same text preprocessing as training data
2. Transform to TF-IDF vector (using trained vocabulary)
3. Generate sentence embedding (if enabled)
4. Create default numeric features
5. Concatenate into query feature vector

### Step 2: Cluster Matching

**Option A: Cluster-First Search** (`use_cluster=True`)
1. Find nearest cluster centroid to query
2. Search only within that cluster
3. **Benefit**: Faster, more focused results

**Option B: Full Search** (`use_cluster=False`)
1. Search all recipes
2. **Benefit**: More comprehensive, no cluster bias

### Step 3: Similarity Calculation

**Cosine Similarity**: Measures angle between vectors (not distance)

```
similarity = (A · B) / (||A|| × ||B||)
```

**Why Cosine?**
- Normalizes for vector magnitude
- Focuses on direction (ingredient proportions)
- Range: -1 to +1 (1 = identical, 0 = orthogonal, -1 = opposite)

### Step 4: Ranking & Filtering

1. Sort recipes by similarity score (descending)
2. Remove duplicates (same recipe name)
3. Exclude user-specified recipes (if provided)
4. Return top-K results

---

## Key Components

### Class: `RecipeRecommender`

Main class encapsulating the entire recommendation system.

#### Initialization Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `n_clusters` | int/None | None | Number of clusters (None = auto-select) |
| `random_state` | int | 42 | Random seed for reproducibility |
| `use_sentence_embeddings` | bool | True | Enable semantic embeddings |
| `embedding_model_name` | str | "all-MiniLM-L6-v2" | Sentence transformer model |
| `auto_cluster_range` | tuple | (10, 80, 10) | K search range (min, max, step) |
| `auto_cluster_sample` | int | 2000 | Sample size for cluster selection |

#### Key Methods

**`load_and_preprocess_data(csv_path)`**
- Loads recipe CSV
- Preprocesses text
- Builds feature matrix
- Auto-selects clusters (if needed)

**`train_clusters()`**
- Trains K-Means model
- Assigns cluster labels
- Prints cluster distribution

**`find_similar_recipes(user_input, k, use_cluster, exclude_recipe_names)`**
- Main recommendation method
- Returns DataFrame with top-K similar recipes

**`find_similar_by_recipe_name(recipe_name, k)`**
- Finds similar recipes to a known recipe in dataset
- Uses full recipe features for better matching

**`describe_clusters(top_terms, top_recipes)`**
- Prints human-readable cluster summaries
- Shows dominant ingredients, numeric profiles, sample recipes

**`save_model(filepath)` / `load_model(filepath)`**
- Persists trained model and preprocessors
- Enables model reuse without retraining

---

## Usage Guide

### Basic Usage

```python
from K_means_Clustering import RecipeRecommender

# Initialize
recommender = RecipeRecommender(n_clusters=None, random_state=42)

# Load and preprocess
recommender.load_and_preprocess_data('recipes.csv')

# Train clusters
recommender.train_clusters()

# Get recommendations
results = recommender.find_similar_recipes(
    user_input="chicken pasta with tomatoes",
    k=5,
    use_cluster=True
)

print(results[['recipe_name', 'similarity_score', 'cluster']])
```

### Interactive Mode

Run the script directly:

```bash
python K-means-Clustering.py
```

This launches an interactive CLI where you can:
1. Enter recipe names or ingredients
2. Get real-time recommendations
3. Explore cluster summaries

### Advanced Configuration

```python
# Custom cluster count
recommender = RecipeRecommender(n_clusters=50)

# Disable embeddings for faster processing
recommender = RecipeRecommender(
    n_clusters=30,
    use_sentence_embeddings=False
)

# Custom auto-selection range
recommender = RecipeRecommender(
    n_clusters=None,
    auto_cluster_range=(20, 100, 5)  # Test 20-100, step 5
)
```

---

## Model Persistence

### Saving a Trained Model

```python
recommender.save_model('recipe_recommender_model.pkl')
```

**Saves**:
- Trained K-Means model
- TF-IDF vectorizer
- Feature scaler
- Recipe DataFrame with cluster labels
- Feature matrix
- All metadata

### Loading a Saved Model

```python
recommender = RecipeRecommender()
recommender.load_model('recipe_recommender_model.pkl')

# Ready to use immediately
results = recommender.find_similar_recipes("chocolate cake", k=5)
```

**Benefits**:
- Skip time-consuming preprocessing
- Consistent results across sessions
- Share models between systems

---

## Understanding Cluster Output

### Cluster Summary Example

```
Cluster 5: 127 recipes (dominant feature: chicken, pasta, tomato)
  Keywords: chicken, pasta, tomato, garlic, olive oil
  Numeric profile: servings: 4.2, rating: 4.1, total_time_minutes: 45.3
  Sample recipes: Chicken Parmesan, Pasta Primavera, Italian Chicken
```

**Interpretation**:
- **127 recipes** in this cluster
- **Dominant ingredients**: chicken, pasta, tomato (most common TF-IDF terms)
- **Average characteristics**: Serves 4.2, rated 4.1/5, takes ~45 minutes
- **Representative recipes**: Examples of what's in this cluster

### Cluster Quality Indicators

**Good Clusters**:
- High silhouette score (> 0.3)
- Clear dominant ingredients
- Similar numeric profiles
- Coherent recipe types

**Poor Clusters**:
- Low silhouette score (< 0.1)
- Mixed/conflicting ingredients
- Wide variance in numeric features
- Unclear theme

---

## Advantages & Limitations

### Advantages

✅ **No Training Data Required**: Works immediately with recipe data  
✅ **Interpretable**: Clusters have clear meanings  
✅ **Fast Inference**: Cluster-first search is efficient  
✅ **Cold Start Friendly**: Works for new users/recipes  
✅ **Scalable**: Handles large recipe databases  

### Limitations

❌ **No Personalization**: Same recommendations for all users  
❌ **Content-Only**: Ignores user preferences/history  
❌ **Cluster Quality**: Depends on feature engineering  
❌ **Fixed Clusters**: Doesn't adapt to new recipe types easily  

### When to Use

**Best For**:
- Content-based discovery
- Recipe exploration
- Similar recipe finding
- Cold start scenarios

**Not Ideal For**:
- Personalized recommendations
- User preference learning
- Collaborative filtering
- Dynamic adaptation

---

## Technical Details

### Distance Metrics

**K-Means uses Euclidean distance**:
```
d(x, μ) = √Σ(xᵢ - μᵢ)²
```

**Recommendations use Cosine similarity**:
```
sim(x, y) = (x · y) / (||x|| × ||y||)
```

**Why different?**
- Euclidean: Absolute distance (for clustering)
- Cosine: Direction similarity (for recommendations)

### Computational Complexity

- **Training**: O(n × k × i × d)
  - n = recipes, k = clusters, i = iterations, d = dimensions
- **Inference**: O(k × d) for cluster search, O(m × d) for similarity
  - m = recipes in cluster

### Memory Requirements

- **Feature Matrix**: ~n × d × 4 bytes (float32)
- **TF-IDF**: Sparse, memory-efficient
- **Embeddings**: Dense, larger memory footprint

---

## Conclusion

The K-Means clustering recipe recommendation system provides a robust, unsupervised approach to grouping and recommending recipes. By combining multiple feature types (text, semantic, numeric) and using automatic cluster selection, it creates meaningful recipe groupings that enable fast, content-based recommendations.

While it lacks personalization capabilities, it excels at recipe discovery, similarity search, and cold-start scenarios where user data is unavailable. The system is designed to be interpretable, scalable, and easy to use, making it an excellent foundation for recipe recommendation applications.

---

## References

- **K-Means Algorithm**: MacQueen, J. (1967). "Some Methods for classification and Analysis of Multivariate Observations"
- **TF-IDF**: Salton, G. & Buckley, C. (1988). "Term-weighting approaches in automatic text retrieval"
- **Sentence Transformers**: Reimers, N. & Gurevych, I. (2019). "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks"

