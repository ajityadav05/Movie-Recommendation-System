import os
import pandas as pd
import numpy as np
import pickle
from src.utils.logger import get_logger
from src.models.tfidf_models import load_vectorizer
from src.models.knn_models import load_knn_model
from src.models.bert_models import load_embeddings

log = get_logger(__name__)


def load_all_models() -> dict:
    """
    Load all pre-trained models from disk.
    
    Returns:
        dict: Dictionary containing all loaded models and embeddings.
    
    Raises:
        FileNotFoundError: If any model file is missing.
        Exception: If loading fails.
    """
    try:
        log.info("Loading all pre-trained models...")
        
        # Load TF-IDF vectorizers
        tfidf_vectorizers = {}
        soup_modes = ['equal_weight', 'overall', 'genre', 'director', 'cast', 'language']
        for mode in soup_modes:
            tfidf_vectorizers[mode] = load_vectorizer(f'soup_{mode}')
        log.info(f"Loaded {len(tfidf_vectorizers)} TF-IDF vectorizers")
        
        # Load KNN models
        knn_models = {}
        for mode in soup_modes:
            knn_models[mode] = load_knn_model(f'soup_{mode}')
        log.info(f"Loaded {len(knn_models)} KNN models")
        
        # Load BERT embeddings
        bert_embeddings = load_embeddings()
        
        # Load KNN BERT model
        try:
            with open('model_artifacts/knn_bert.pkl', 'rb') as f:
                knn_bert = pickle.load(f)
            log.info("Loaded KNN BERT model")
        except FileNotFoundError:
            log.error("KNN BERT model not found")
            raise
        
        log.info("All models loaded successfully!")
        
        return {
            'tfidf_vectorizers': tfidf_vectorizers,
            'knn_models': knn_models,
            'bert_embeddings': bert_embeddings,
            'knn_bert': knn_bert
        }
    
    except Exception as e:
        log.error(f"Error loading models: {e}")
        raise


def validate_inputs(data: pd.DataFrame, movie_name: str, mode: str, n: int, method: str) -> None:
    """
    Validate recommendation function inputs.
    
    Args:
        data (pd.DataFrame): Movie dataset.
        movie_name (str): Movie to get recommendations for.
        mode (str): Recommendation mode.
        n (int): Number of recommendations.
        method (str): Recommendation method.
    
    Raises:
        ValueError: If inputs are invalid.
    """
    if not isinstance(data, pd.DataFrame) or data.empty:
        raise ValueError("data must be a non-empty DataFrame")
    
    if not isinstance(movie_name, str) or not movie_name.strip():
        raise ValueError("movie_name must be a non-empty string")
    
    if movie_name not in data['movie_title'].values:
        similar = data[data['movie_title'].str.contains(movie_name, case=False, na=False)]['movie_title'].head(3).tolist()
        msg = f"Movie '{movie_name}' not found"
        if similar:
            msg += f". Did you mean: {similar}?"
        raise ValueError(msg)
    
    if not isinstance(n, int) or n < 1:
        raise ValueError("n must be a positive integer")
    
    valid_modes = ['equal_weight', 'overall', 'genre', 'director', 'cast', 'language']
    if mode not in valid_modes:
        raise ValueError(f"mode must be one of {valid_modes}, got '{mode}'")
    
    valid_methods = ['tfidf', 'bert']
    if method not in valid_methods:
        raise ValueError(f"method must be one of {valid_methods}, got '{method}'")

def recommend_tfidf(data: pd.DataFrame, movie_name: str, mode: str, n: int, 
                    tfidf_vectorizer, knn_model, score_weight: float = 0.2) -> pd.DataFrame:
    """
    Get recommendations using TF-IDF and KNN with optional IMDB score blending.
    """
    try:
        log.info(f"Getting TF-IDF recommendations for '{movie_name}' (mode={mode}, n={n})")
        
        # Get movie index
        idx = data[data['movie_title'] == movie_name].index[0]
        
        # Get soup column name
        soup_col = f'soup_{mode}'
        
        # Check if soup column exists, if not recreate it
        if soup_col not in data.columns:
            log.warning(f"Soup column '{soup_col}' not found. Data may not be processed.")
            log.warning("Make sure to run training first: python main.py --mode train --data <path>")
            raise ValueError(f"Soup column '{soup_col}' not found in data. Please run training first.")
        
        # Transform query movie
        query_vector = tfidf_vectorizer.transform(data.loc[[idx], [soup_col]])
        
        # Find nearest neighbors
        distances, indices = knn_model.kneighbors(query_vector)
        similarity_scores = 1 - distances[0]
        
        # Build results
        results = []
        for i, sim in zip(indices[0], similarity_scores):
            if i != idx:  # Exclude query movie
                imdb = data.iloc[i]['imdb_score']
                final_score = (1 - score_weight) * sim + score_weight * (imdb / 10)
                results.append({
                    'title': data.iloc[i]['movie_title'],
                    'genres': data.iloc[i]['genres'],
                    'director': data.iloc[i]['director_name'],
                    'imdb_score': round(imdb, 2),
                    'similarity': round(sim, 4),
                    'final_score': round(final_score, 4)
                })
        
        # Sort by final score and return top n
        df_results = pd.DataFrame(results).sort_values('final_score', ascending=False).head(n).reset_index(drop=True)
        log.info(f"Returned {len(df_results)} TF-IDF recommendations")
        return df_results
    
    except Exception as e:
        log.error(f"Error getting TF-IDF recommendations: {e}")
        raise


def recommend_bert(data: pd.DataFrame, movie_name: str, n: int, 
                   bert_embeddings, knn_bert) -> pd.DataFrame:
    """
    Get recommendations using BERT embeddings and KNN.
    
    Args:
        data (pd.DataFrame): Movie dataset.
        movie_name (str): Query movie title.
        n (int): Number of recommendations to return.
        bert_embeddings: BERT embedding matrix.
        knn_bert: Fitted KNN model on BERT embeddings.
    
    Returns:
        pd.DataFrame: Recommendations with columns [title, genres, director, imdb_score, similarity].
    
    Raises:
        Exception: If recommendation fails.
    """
    try:
        log.info(f"Getting BERT recommendations for '{movie_name}' (n={n})")
        
        # Get movie index
        idx = data[data['movie_title'] == movie_name].index[0]
        
        # Find nearest neighbors using BERT embeddings
        distances, indices = knn_bert.kneighbors([bert_embeddings[idx]])
        similarity_scores = 1 - distances[0]
        
        # Build results
        results = []
        for i, sim in zip(indices[0], similarity_scores):
            if i != idx:  # Exclude query movie
                results.append({
                    'title': data.iloc[i]['movie_title'],
                    'genres': data.iloc[i]['genres'],
                    'director': data.iloc[i]['director_name'],
                    'imdb_score': round(data.iloc[i]['imdb_score'], 2),
                    'similarity': round(sim, 4)
                })
        
        # Return top n
        df_results = pd.DataFrame(results).head(n).reset_index(drop=True)
        log.info(f"Returned {len(df_results)} BERT recommendations")
        return df_results
    
    except Exception as e:
        log.error(f"Error getting BERT recommendations: {e}")
        raise


def recommend(data: pd.DataFrame, movie_name: str, method: str = 'tfidf', mode: str = 'overall', 
              n: int = 10, score_weight: float = 0.2, models: dict = None) -> pd.DataFrame:
    """
    Get movie recommendations using specified method and mode.
    
    Args:
        data (pd.DataFrame): Movie dataset (must have movie_title, genres, director_name, imdb_score).
        movie_name (str): Title of the movie to get recommendations for.
        method (str): Recommendation method ('tfidf' or 'bert'). Default: 'tfidf'.
        mode (str): For TF-IDF, the soup mode to use. Options: 
                    'equal_weight', 'overall', 'genre', 'director', 'cast', 'language'. 
                    Ignored for BERT. Default: 'overall'.
        n (int): Number of recommendations to return. Default: 10.
        score_weight (float): For TF-IDF, blend of similarity (1-w) and IMDB score (w). 
                             Range: 0 (pure similarity) to 1 (pure IMDB). Default: 0.2.
        models (dict): Pre-loaded models dict from load_all_models(). If None, loads on first call.
    
    Returns:
        pd.DataFrame: Recommendations with similarity and IMDB scores.
    
    Raises:
        ValueError: If inputs are invalid or movie not found.
        Exception: If recommendation fails.
    
    Example:
        >>> data = pd.read_csv('movies.csv')
        >>> models = load_all_models()
        >>> recommendations = recommend(data, 'The Dark Knight', method='tfidf', mode='overall', n=10, models=models)
        >>> print(recommendations)
    """
    try:
        # Validate inputs
        validate_inputs(data, movie_name, mode, n, method)
        
        # Load models if not provided
        if models is None:
            log.info("Loading models (first call)...")
            models = load_all_models()
        
        # Get recommendations based on method
        if method == 'tfidf':
            vectorizer = models['tfidf_vectorizers'][mode]
            knn_model = models['knn_models'][mode]
            recommendations = recommend_tfidf(data, movie_name, mode, n, vectorizer, knn_model, score_weight)

        elif method == 'bert':
            recommendations = recommend_bert(data, movie_name, n, models['bert_embeddings'], models['knn_bert'])
        
        log.info(f"Recommendation complete. Returned {len(recommendations)} movies for '{movie_name}'")
        return recommendations
    
    except Exception as e:
        log.error(f"Error in recommend function: {e}")
        raise


if __name__ == "__main__":
    """
    Example usage of the recommender.
    """
    try:
        processed_data_path = "model_artifacts/processed_data.pkl"

        # Load data
        log.info("Loading movie data...")
        if os.path.exists(processed_data_path):
            data = pd.read_pickle(processed_data_path)
            log.info(f"Loaded processed data from {processed_data_path} with {len(data)} movies")
        else:
            raise FileNotFoundError(
                "Processed data not found. "
                "Run the training pipeline first: python main.py --mode train --data notebook/dataset/movie_metadata.csv"
            )

        if 'movie_title' in data.columns:
            data['movie_title'] = data['movie_title'].astype(str).str.strip()

        # Load models
        log.info("Loading recommendation models...")
        models = load_all_models()
        
        # Get recommendations
        movie_to_recommend = "The Dark Knight"  # Change this
        
        log.info(f"\n{'='*70}")
        log.info(f"GETTING RECOMMENDATIONS FOR: {movie_to_recommend}")
        log.info(f"{'='*70}")
        
        # TF-IDF recommendations (overall mode)
        print("\n[TF-IDF - Overall Mode]")
        recs_tfidf = recommend(data, movie_to_recommend, method='tfidf', mode='overall', n=10, models=models)
        print(recs_tfidf.to_string(index=False))
        
        # BERT recommendations
        print("\n[BERT - Semantic Similarity]")
        recs_bert = recommend(data, movie_to_recommend, method='bert', n=10, models=models)
        print(recs_bert.to_string(index=False))
    
    except Exception as e:
        log.error(f"Error: {e}")
        raise