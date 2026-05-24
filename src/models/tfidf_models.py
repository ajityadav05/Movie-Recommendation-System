import pandas as pd
import os
import pickle
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from src.utils.logger import get_logger
log = get_logger(__name__)

def save_vectorizer(vectorizer, mode, artifact_dir='model_artifacts'):
    """Save fitted vectorizer to disk."""
    try:
        os.makedirs(artifact_dir, exist_ok=True)
        path = f"{artifact_dir}/tfidf_{mode}.pkl"
        with open(path, 'wb') as f:
            pickle.dump(vectorizer, f)
        log.info(f"Saved vectorizer: {path}")
    except Exception as e:
        log.error(f"Error saving vectorizer: {e}")
        raise

def load_vectorizer(mode, artifact_dir='model_artifacts'):
    """Load vectorizer from disk."""
    try:
        path = f"{artifact_dir}/tfidf_{mode}.pkl"
        with open(path, 'rb') as f:
            vectorizer = pickle.load(f)
        log.info(f"Loaded vectorizer: {path}")
        return vectorizer
    except Exception as e:
        log.error(f"Error loading vectorizer: {e}")
        raise

def convert_soup_to_tfidf_matrix(data: pd.DataFrame, soup_column: str, mode: str) -> tuple:

    """
    Convert 'soup' column to TF-IDF matrix for movie dataset.

    Args:
        data (pd.DataFrame): Movie data with required columns, converted data types, duplicates handled, missing values handled, consistent string format, and 'soup' column created.
        soup_column (str): Name of the 'soup' column to convert to TF-IDF matrix.

    Returns:
        tuple: (TfidfVectorizer, sparse matrix)
    """
    try:

        if soup_column not in data.columns:
            raise ValueError(f"Column '{soup_column}' not in data")
        
        log.info(f"Starting to convert '{soup_column}' column to TF-IDF matrix. Shape: {data.shape}")
        tfidf_vectorizer = TfidfVectorizer(stop_words='english')
        tfidf_matrix = tfidf_vectorizer.fit_transform(data[soup_column])
        save_vectorizer(tfidf_vectorizer, mode)
        log.info(f"TF-IDF matrix created successfully with shape: {tfidf_matrix.shape}")
    
    except Exception as e:
        log.error(f"Error converting '{soup_column}' column to TF-IDF matrix: {e}")
        raise
    
    return tfidf_vectorizer, tfidf_matrix

def build_all_tfidf_matrices(data: pd.DataFrame) -> dict:

    """
    Build TF-IDF matrices for all 'soup' columns in movie dataset.

    Args:
        data (pd.DataFrame): Movie data with required columns, converted data types, duplicates handled, missing values handled, consistent string format, and all 'soup' columns created.

    Returns:
        dict: Dictionary containing TfidfVectorizer and TF-IDF matrix for each 'soup' column.
    """
    try:

        log.info(f"Starting to build TF-IDF matrices for all 'soup' columns. Shape: {data.shape}")
        tfidf_matrices = {}
        for soup_column in ['soup_equal_weight', 'soup_overall', 'soup_genre', 
                            'soup_director','soup_cast','soup_language']:
            vectorizer, matrix = convert_soup_to_tfidf_matrix(data, soup_column, soup_column)
            tfidf_matrices[soup_column] = (vectorizer, matrix)
        
        log.info("All TF-IDF matrices built successfully.")
    
    except Exception as e:
        log.error(f"Error building TF-IDF matrices for all 'soup' columns: {e}")
        raise
    
    return tfidf_matrices

if __name__ == "__main__":
    # Example usage
    try:
        from src.data_loader import load_data
        from src.data_validator import keep_required_columns, convert_data_types, handle_duplicates, handle_missing_values
        from src.feature_engineering import make_consistent_string_format, create_soup_equal_weight, create_all_weighted_soups
        df = load_data("notebook/dataset/movie_metadata.csv")
        log.info("Data loaded for TF-IDF matrix creation. Starting validation steps.")

        df = keep_required_columns(df)
        df = convert_data_types(df)
        df = handle_duplicates(df)
        df = handle_missing_values(df)
        log.info("Data validation completed successfully. Starting feature engineering steps.")

        df = make_consistent_string_format(df)
        df = create_soup_equal_weight(df)
        df = create_all_weighted_soups(df)
        log.info("Feature engineering completed successfully.")

        tfidf_matrices = build_all_tfidf_matrices(df)
        for soup_column, (vectorizer, matrix) in tfidf_matrices.items():
            print(f"{soup_column}: TF-IDF matrix shape: {matrix.shape}")
        log.info("TF-IDF matrices built and vectorizers saved successfully.")

    except Exception as e:
        log.error(f"Error building TF-IDF matrices: {e}")
        raise