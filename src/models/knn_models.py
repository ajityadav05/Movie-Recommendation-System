import pandas as pd
import os
import pickle
import numpy as np
from sklearn.neighbors import NearestNeighbors
from src.utils.logger import get_logger
log = get_logger(__name__)

def save_knn_model(model, mode, artifact_dir='model_artifacts'):
    """Save fitted KNN model to disk."""
    try:
        os.makedirs(artifact_dir, exist_ok=True)
        path = f"{artifact_dir}/knn_{mode}.pkl"
        with open(path, 'wb') as f:
            pickle.dump(model, f)
        log.info(f"Saved KNN model: {path}")
    except Exception as e:
        log.error(f"Error saving KNN model: {e}")
        raise

def load_knn_model(mode, artifact_dir='model_artifacts'):
    """Load KNN model from disk."""
    try:
        path = f"{artifact_dir}/knn_{mode}.pkl"
        with open(path, 'rb') as f:
            model = pickle.load(f)
        log.info(f"Loaded KNN model: {path}")
        return model
    except Exception as e:
        log.error(f"Error loading KNN model: {e}")
        raise

def fit_knn_model(tfidf_matrix, mode, n_neighbors=10):

    """
    Fit KNN model on TF-IDF matrix for movie dataset.

    Args:
        tfidf_matrix (sparse matrix): TF-IDF matrix created from 'soup' column.
        mode (str): Mode to identify the model (e.g., 'content').
        n_neighbors (int): Number of neighbors to use for KNN.
    Returns:
        NearestNeighbors: Fitted KNN model.
    """
    try:
        log.info(f"Starting to fit KNN model with n_neighbors={n_neighbors}. TF-IDF matrix shape: {tfidf_matrix.shape}")
        knn_model = NearestNeighbors(n_neighbors=n_neighbors, metric='cosine')
        knn_model.fit(tfidf_matrix)
        save_knn_model(knn_model, mode)
        log.info("KNN model fitted successfully.")
    
    except Exception as e:
        log.error(f"Error fitting KNN model: {e}")
        raise
    
    return knn_model

def build_all_knn_models(tfidf_matrices: dict, n_neighbors=10) -> dict:
    """
    Build KNN models for all TF-IDF matrices in movie dataset.

    Args:
        tfidf_matrices (dict): Dictionary of TF-IDF matrices for different modes.
        n_neighbors (int): Number of neighbors to use for KNN.
    Returns:
        dict: Dictionary of fitted KNN models for each mode.
    """
    try:
        knn_models = {}
        for mode, (vectorizer, tfidf_matrix) in tfidf_matrices.items():
            log.info(f"Building KNN model for mode: {mode}")
            knn_models[mode] = fit_knn_model(tfidf_matrix, mode, n_neighbors)
            log.info(f"KNN model built for mode: {mode}")
    except Exception as e:
        log.error(f"Error building KNN models: {e}")
        raise

    return knn_models
    

if __name__ == "__main__":
    # Example usage
    try:
        from src.data_loader import load_data
        from src.data_validator import keep_required_columns, convert_data_types, handle_duplicates, handle_missing_values
        from src.feature_engineering import make_consistent_string_format, create_soup_equal_weight, create_all_weighted_soups
        from src.models.tfidf_models import build_all_tfidf_matrices

        df = load_data("notebook/dataset/movie_metadata.csv")
        log.info("Data loaded for KNN model creation. Starting validation steps.")
        df = keep_required_columns(df)
        df = convert_data_types(df)
        df = handle_duplicates(df)
        df = handle_missing_values(df)
        log.info("Data validation completed successfully. Starting feature engineering steps.")
        df = make_consistent_string_format(df)
        df = create_soup_equal_weight(df)
        df = create_all_weighted_soups(df)
        log.info("Feature engineering completed successfully. Starting TF-IDF matrix creation.")
        tfidf_matrices = build_all_tfidf_matrices(df)
        log.info("TF-IDF matrices created successfully. Starting KNN model creation.")
        knn_models = build_all_knn_models(tfidf_matrices)
        log.info("KNN models created successfully.")

    except Exception as e:
        log.error(f"Error in KNN model creation: {e}")
        raise