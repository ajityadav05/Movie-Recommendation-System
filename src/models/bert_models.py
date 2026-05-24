import pandas as pd
import numpy as np
import os
import pickle
from sentence_transformers import SentenceTransformer
from src.utils.logger import get_logger

log = get_logger(__name__)

def create_description(row: pd.Series) -> str:
    """
    Create natural language description from movie features.
    """
    try:
        genres = row['genres'].replace('_', ' ')
        director = row['director_name'].replace('_', ' ').title()
        actor1 = row['actor_1_name'].replace('_', ' ').title()
        actor2 = row['actor_2_name'].replace('_', ' ').title()
        actor3 = row['actor_3_name'].replace('_', ' ').title()
        keywords = row['plot_keywords'].replace('_', ' ')
        rating = row['content_rating'].upper()
        country = row['country'].title()
        
        # Handle empty year
        try:
            year = str(int(float(row['title_year'])))
        except (ValueError, TypeError):
            year = 'Unknown'  # Default if year is invalid
        
        description = (
            f"A {genres} film released in {year}, "
            f"directed by {director}, "
            f"starring {actor1}, {actor2} and {actor3}. "
            f"Themes include {keywords}. "
            f"Rated {rating}, produced in {country}."
        )
        return description
    
    except Exception as e:
        log.error(f"Error creating description: {e}")
        raise

def save_embeddings(embeddings: np.ndarray, artifact_dir: str = 'model_artifacts') -> None:
    """
    Save BERT embeddings to disk as numpy file.
    
    Args:
        embeddings (np.ndarray): Embedding matrix.
        artifact_dir (str): Directory to save embeddings.
    
    Raises:
        Exception: If saving fails.
    """
    try:
        os.makedirs(artifact_dir, exist_ok=True)
        path = f"{artifact_dir}/bert_embeddings.npy"
        np.save(path, embeddings)
        log.info(f"Saved BERT embeddings: {path}. Shape: {embeddings.shape}")
    
    except Exception as e:
        log.error(f"Error saving embeddings: {e}")
        raise


def load_embeddings(artifact_dir: str = 'model_artifacts') -> np.ndarray:
    """
    Load BERT embeddings from disk.
    
    Args:
        artifact_dir (str): Directory containing embeddings.
    
    Returns:
        np.ndarray: Embedding matrix.
    
    Raises:
        FileNotFoundError: If embeddings file not found.
        Exception: If loading fails.
    """
    try:
        path = f"{artifact_dir}/bert_embeddings.npy"
        embeddings = np.load(path)
        log.info(f"Loaded BERT embeddings: {path}. Shape: {embeddings.shape}")
        return embeddings
    
    except FileNotFoundError:
        log.error(f"Embeddings file not found: {path}")
        raise
    
    except Exception as e:
        log.error(f"Error loading embeddings: {e}")
        raise


def generate_bert_embeddings(data: pd.DataFrame, model_name: str = 'all-MiniLM-L6-v2', batch_size: int = 64) -> np.ndarray:
    """
    Generate BERT embeddings from movie descriptions.
    
    Args:
        data (pd.DataFrame): Movie data with all features.
        model_name (str): SentenceTransformer model to use.
        batch_size (int): Batch size for encoding.
    
    Returns:
        np.ndarray: Embedding matrix with shape (n_movies, embedding_dim).
    
    Raises:
        ValueError: If data is empty or descriptions not created.
        Exception: If embedding generation fails.
    """
    try:
        if data.empty:
            log.error("Data is empty")
            raise ValueError("Data is empty")
        
        log.info(f"Creating descriptions for {len(data)} movies...")
        data['description'] = data.apply(create_description, axis=1)
        log.info(f"Descriptions created successfully.")
        
        log.info(f"Loading SentenceTransformer model: {model_name}")
        model = SentenceTransformer(model_name)
        
        log.info(f"Generating BERT embeddings for {len(data)} movies with batch_size={batch_size}...")
        embeddings = model.encode(
            data['description'].tolist(),
            show_progress_bar=True,
            batch_size=batch_size
        )
        
        log.info(f"BERT embeddings generated successfully. Shape: {embeddings.shape}")
        return embeddings
    
    except Exception as e:
        log.error(f"Error generating BERT embeddings: {e}")
        raise


def build_bert_embeddings(data: pd.DataFrame, model_name: str = 'all-MiniLM-L6-v2', batch_size: int = 64) -> np.ndarray:
    """
    Orchestrator: create descriptions, generate embeddings, and save to disk.
    
    Args:
        data (pd.DataFrame): Movie data with all required columns and consistent string format.
        model_name (str): SentenceTransformer model to use.
        batch_size (int): Batch size for encoding.
    
    Returns:
        np.ndarray: Embedding matrix.
    
    Raises:
        Exception: If any step fails.
    """
    try:
        if not isinstance(data, pd.DataFrame):
            log.error(f"Expected DataFrame, got {type(data)}")
            raise TypeError(f"data must be DataFrame, got {type(data)}")
        
        if data.empty:
            log.error("Data is empty")
            raise ValueError("Data is empty")
        
        log.info(f"Starting BERT embeddings pipeline. Data shape: {data.shape}")
        
        # Generate embeddings
        embeddings = generate_bert_embeddings(data, model_name, batch_size)
        
        # Save embeddings
        save_embeddings(embeddings)
        
        log.info(f"BERT embeddings pipeline complete. Final shape: {embeddings.shape}")
        return embeddings
    
    except Exception as e:
        log.error(f"Error in BERT embeddings pipeline: {e}")
        raise

if __name__ == "__main__":
    # Example usage
    try:
        from src.data_loader import load_data
        from src.data_validator import keep_required_columns, convert_data_types, handle_duplicates, handle_missing_values
        from src.feature_engineering import make_consistent_string_format, create_soup_equal_weight, create_all_weighted_soups
        from src.models.knn_models import build_all_knn_models, save_knn_model, fit_knn_model
        
        df = load_data("notebook/dataset/movie_metadata.csv")
        log.info("Data loaded for BERT embedding generation. Starting validation steps.")
        
        df = keep_required_columns(df)
        df = convert_data_types(df)
        df = handle_duplicates(df)
        df = handle_missing_values(df)
        log.info("Data validation completed successfully. Starting feature engineering steps.")

        df = make_consistent_string_format(df)
        df = create_soup_equal_weight(df)
        df = create_all_weighted_soups(df)
        log.info("Feature engineering completed successfully. Starting BERT embedding generation.")
        
        embeddings = build_bert_embeddings(df)
        save_embeddings(embeddings) 
        log.info(f"BERT embeddings generated and saved successfully. Shape: {embeddings.shape}")
    
        knn_bert = fit_knn_model(embeddings, mode='bert', n_neighbors=10)
        save_knn_model(knn_bert, 'bert')
        log.info("KNN model fitted and saved successfully using BERT embeddings.")
    except Exception as e:
        log.error(f"Error in BERT embedding generation: {e}")
        raise