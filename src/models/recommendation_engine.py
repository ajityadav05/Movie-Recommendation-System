import pandas as pd
import os
import pickle
import numpy as np
from sklearn.neighbors import NearestNeighbors
from src.utils.logger import get_logger
from src.data_loader import load_data
from src.data_validator import (
    keep_required_columns,
    convert_data_types,
    handle_duplicates,
    handle_missing_values
)
from src.feature_engineering import (
    make_consistent_string_format,
    create_soup_equal_weight,
    create_all_weighted_soups
)
from src.models.tfidf_models import build_all_tfidf_matrices
from src.models.knn_models import build_all_knn_models, save_knn_model
from src.models.bert_models import build_bert_embeddings

log = get_logger(__name__)


def load_and_validate_data(file_path: str) -> pd.DataFrame:
    """
    Load and validate movie dataset.
    
    Args:
        file_path (str): Path to movie CSV file.
    
    Returns:
        pd.DataFrame: Validated and cleaned movie data.
    
    Raises:
        Exception: If loading or validation fails.
    """
    try:
        log.info(f"Loading data from {file_path}")
        data = load_data(file_path)
        
        log.info("Validating and cleaning data")
        data = keep_required_columns(data)
        data = convert_data_types(data)
        data = handle_duplicates(data)
        data = handle_missing_values(data)
        
        log.info(f"Data validation complete. Final shape: {data.shape}")
        return data
    
    except Exception as e:
        log.error(f"Error loading and validating data: {e}")
        raise


def create_features(data: pd.DataFrame) -> pd.DataFrame:
    """
    Create feature soups for recommendation models.
    
    Args:
        data (pd.DataFrame): Validated and cleaned movie data.
    
    Returns:
        pd.DataFrame: Data with feature soups created.
    
    Raises:
        Exception: If feature creation fails.
    """
    try:
        log.info("Creating feature soups")
        data = make_consistent_string_format(data)
        data = create_soup_equal_weight(data)
        data = create_all_weighted_soups(data)
        
        soup_cols = ['soup_equal_weight', 'soup_overall', 'soup_genre', 'soup_director', 'soup_cast', 'soup_language']
        log.info(f"Feature soups created: {soup_cols}")
        return data
    
    except Exception as e:
        log.error(f"Error creating features: {e}")
        raise


def build_tfidf_knn_models(data: pd.DataFrame) -> dict:
    """
    Build TF-IDF vectorizers and KNN models for all soup modes.
    
    Args:
        data (pd.DataFrame): Data with feature soups.
    
    Returns:
        dict: Dictionary of TF-IDF and KNN models.
    
    Raises:
        Exception: If model building fails.
    """
    try:
        log.info("Building TF-IDF and KNN models")
        
        # Build TF-IDF matrices
        tfidf_matrices = build_all_tfidf_matrices(data)
        log.info(f"Built {len(tfidf_matrices)} TF-IDF matrices")
        
        # Build KNN models
        knn_models = build_all_knn_models(tfidf_matrices, n_neighbors=11)
        log.info(f"Built {len(knn_models)} KNN models")
        
        return {
            'tfidf_matrices': tfidf_matrices,
            'knn_models': knn_models
        }
    
    except Exception as e:
        log.error(f"Error building TF-IDF and KNN models: {e}")
        raise


def build_bert_knn_model(data: pd.DataFrame) -> dict:
    """
    Build BERT embeddings and KNN model.
    
    Args:
        data (pd.DataFrame): Data with feature soups and consistent string format.
    
    Returns:
        dict: Dictionary with embeddings and KNN model.
    
    Raises:
        Exception: If model building fails.
    """
    try:
        log.info("Building BERT embeddings and KNN model")
        
        # Generate BERT embeddings
        embeddings = build_bert_embeddings(data, batch_size=64)
        log.info(f"Generated BERT embeddings with shape: {embeddings.shape}")
        
        # Build KNN on BERT embeddings
        log.info("Building KNN model on BERT embeddings")
        knn_bert = NearestNeighbors(n_neighbors=11, metric='cosine')
        knn_bert.fit(embeddings)
        
        # Save KNN BERT model
        os.makedirs('model_artifacts', exist_ok=True)
        path = 'model_artifacts/knn_bert.pkl'
        with open(path, 'wb') as f:
            pickle.dump(knn_bert, f)
        log.info(f"Saved KNN BERT model: {path}")
        
        return {
            'embeddings': embeddings,
            'knn_model': knn_bert
        }
    
    except Exception as e:
        log.error(f"Error building BERT and KNN model: {e}")
        raise


def train_recommendation_pipeline(file_path: str) -> dict:
    """
    Complete training pipeline: load data → create features → build all models.
    
    Args:
        file_path (str): Path to movie CSV file.
    
    Returns:
        dict: All trained models and data.
    
    Raises:
        Exception: If any step fails.
    """
    try:
        log.info("="*70)
        log.info("STARTING RECOMMENDATION ENGINE TRAINING PIPELINE")
        log.info("="*70)
        
        # Phase 1: Load and validate
        log.info("\n[Phase 1] Loading and validating data...")
        data = load_and_validate_data(file_path)
        
        # Phase 2: Create features
        log.info("\n[Phase 2] Creating feature soups...")
        data = create_features(data)
        
        # Phase 3: Build TF-IDF and KNN models
        log.info("\n[Phase 3] Building TF-IDF and KNN models...")
        tfidf_knn = build_tfidf_knn_models(data)
        
        # Phase 4: Build BERT embeddings and KNN
        log.info("\n[Phase 4] Building BERT embeddings and KNN...")
        bert_knn = build_bert_knn_model(data)
        
        #  NEW: Save processed data with soups
        log.info("\nSaving processed data...")
        data.to_pickle('model_artifacts/processed_data.pkl')
        log.info("Saved processed data: model_artifacts/processed_data.pkl")
        
        
        # Summary
        log.info("\n" + "="*70)
        log.info("TRAINING PIPELINE COMPLETE")
        log.info("="*70)
        log.info(f"Data shape: {data.shape}")
        log.info(f"TF-IDF models: {len(tfidf_knn['tfidf_matrices'])}")
        log.info(f"KNN models: {len(tfidf_knn['knn_models'])}")
        log.info(f"BERT embeddings shape: {bert_knn['embeddings'].shape}")
        log.info(f"All models saved to: model_artifacts/")
        log.info("="*70 + "\n")
        
        return {
            'data': data,
            'tfidf_matrices': tfidf_knn['tfidf_matrices'],
            'knn_models': tfidf_knn['knn_models'],
            'bert_embeddings': bert_knn['embeddings'],
            'knn_bert': bert_knn['knn_model']
        }
    
    except Exception as e:
        log.error(f"Error in recommendation pipeline: {e}")
        raise


if __name__ == "__main__":
    """
    Example usage: Run the complete training pipeline.
    
    python recommendation_engine.py
    """
    try:
        # Load data file path (adjust as needed)
        file_path = "notebook/dataset/movie_metadata.csv"  # Change this to your data path
        
        # Run pipeline
        models = train_recommendation_pipeline(file_path)
        
        log.info("Training complete! Models are ready for inference.")
        log.info("Use recommender.py to load models and get recommendations.")
    
    except Exception as e:
        log.error(f"Pipeline execution failed: {e}")
        raise