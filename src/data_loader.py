import pandas as pd
from src.utils.logger import get_logger
log = get_logger(__name__)

def load_data(file_path: str) -> pd.DataFrame:
  
    """
    Load movie dataset from CSV.

    Args:
        file_path (str): Path to movie CSV file.
    
    Returns:
        pd.DataFrame: Raw movie data with all columns from CSV.
    
    Raises:
        ValueError: If file_path is invalid or CSV is empty.
        FileNotFoundError: If file does not exist.
        Exception: For CSV parsing errors.
    """
    if not file_path or not isinstance(file_path, str):
        log.error(f"Invalid file_path: {file_path}")
        raise ValueError(f"file_path must be a non-empty string, got {type(file_path)}")
    

    try:
        data = pd.read_csv(file_path)
        log.info(f"Data loaded successfully from {file_path}")

        if data.empty:
            log.warning(f"Loaded data is empty from {file_path}")
            raise ValueError(f"CSV file is empty: {file_path}")
        
        return data
    
    except FileNotFoundError:
        log.error(f"File not found: {file_path}")
        raise

    except Exception as e:
        log.error(f"Failed to load data from {file_path}: {e}")
        raise
        
if __name__ == "__main__":
    # Example usage
    try:
        df = load_data("notebook/dataset/movie_metadata.csv")
        print(df.head())
    except Exception as e:
        log.error(f"Error loading data: {e}")
        raise