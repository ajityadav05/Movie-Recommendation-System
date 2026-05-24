import pandas as pd
import numpy as np
from src.utils.logger import get_logger
log = get_logger(__name__)



def make_consistent_string_format(data: pd.DataFrame) -> pd.DataFrame:

    """
    Make consistent string format for column names in movie dataset.

    Args:
        data (pd.DataFrame): Movie data with required columns, converted data types, duplicates handled, and missing values handled.

    Returns:
        pd.DataFrame: Movie data with consistent string format.
    """
    try:


        log.info(f"Starting to make consistent string format. Shape: {data.shape}")
        # Convert to lowercase and replace spaces with underscores for consistency
        data['director_name'] = data['director_name'].str.lower().str.replace(' ', '_' )
        data['actor_1_name'] = data['actor_1_name'].str.lower().str.replace(' ', '_' )
        data['actor_2_name'] = data['actor_2_name'].str.lower().str.replace(' ', '_' )
        data['actor_3_name'] = data['actor_3_name'].str.lower().str.replace(' ', '_' )
        data['language'] = data['language'].str.lower()
        data['country'] = data['country'].str.lower()
        data['content_rating'] = data['content_rating'].str.lower().str.replace(' ', '_')
        data['genres'] = data['genres'].str.lower().str.replace('|', ' ')
        data['plot_keywords'] = data['plot_keywords'].str.lower().str.replace(' ', '_').str.replace('|', ' ')
        data['movie_title'] = data['movie_title'].str.strip()
        
        log.info("Consistent string format applied successfully.")
    
    except Exception as e:
        log.error(f"Error making consistent string format: {e}")
        raise
    
    return data


def create_soup_equal_weight(data: pd.DataFrame) -> pd.DataFrame:

    """
    Create 'soup' column by combining genres and plot_keywords for movie dataset.

    Args:
        data (pd.DataFrame): Movie data with required columns, converted data types, duplicates handled, missing values handled, and consistent string format.  
    Returns:
        pd.DataFrame: Movie data with 'soup' column created.        
    """
    try:

        log.info(f"Starting to create 'soup' column. Shape: {data.shape}")
        data['soup_equal_weight'] = (
                        data['genres'] + ' ' +
                        data['plot_keywords'] + ' ' +
                        data['director_name'] + ' ' +
                        data['actor_1_name'] + ' ' +
                        data['actor_2_name'] + ' ' +
                        data['actor_3_name'] + ' ' +
                        data['country'] + ' ' +
                        data['language'] + ' ' +
                        data['content_rating']
                        )
        log.info("'soup' column created successfully.")
    
    except Exception as e:
        log.error(f"Error creating 'soup' column: {e}")
        raise
    
    return data

def create_all_weighted_soups(data: pd.DataFrame) -> pd.DataFrame:

    """
    creating multiple soup columns with different weighting strategies to capture various aspects of movie similarity. This allows 
    for more flexible and nuanced recommendations based on different user preferences and similarity criteria.

    Args:
        data (pd.DataFrame): Movie data with required columns, converted data types, duplicates handled, missing values handled, and 
        consistent string format.

    Returns:
        pd.DataFrame: Movie data with 'soup_weighted' column created.
    """
    try:

        log.info(f"Starting to create 'soup_weighted' column. Shape: {data.shape}")
        # Mode 1: Overall — balanced combination of all features with some weighting
        data['soup_overall'] = (
                                    (data['genres'] + ' ') * 2 +
                                    (data['plot_keywords'] + ' ') * 2 +
                                    (data['director_name'] + ' ') * 3 +
                                    (data['actor_1_name'] + ' ') * 2 +
                                    data['actor_2_name'] + ' ' +
                                    data['actor_3_name'] + ' ' +
                                    data['country'] + ' ' +
                                    data['language'] + ' ' +
                                    data['content_rating']
                            )
        log.info("'soup_overall' column created successfully.")

        # Mode 2: Genre — focus on content and themes
        data['soup_genre'] = (
            (data['genres'] + ' ') * 3 +
            (data['plot_keywords'] + ' ') * 2
                     )
        log.info("'soup_genre' column created successfully.")
        
        # Mode 3: Director — focus on director's style
        data['soup_director'] = (
            (data['director_name'] + ' ') * 4 +
            (data['genres'] + ' ') * 2 +
            data['plot_keywords']
                    )
        log.info("'soup_director' column created successfully.")

        # Mode 4: Cast — focus on familiar actors
        data['soup_cast'] = (
            (data['actor_1_name'] + ' ') * 3 +
            (data['actor_2_name'] + ' ') * 2 +
            data['actor_3_name'] + ' ' +
            (data['genres'] + ' ') * 2
                    )
        log.info("'soup_cast' column created successfully.")

        # Mode 5: Language — focus on regional/language-based cinema
        data['soup_language'] = (
            (data['language'] + ' ') * 3 +
            (data['country'] + ' ') * 2 +
            (data['genres'] + ' ') * 2 +
            data['content_rating']
                        )
        log.info("'soup_language' column created successfully.")
            
    except Exception as e:
        log.error(f"Error creating 'soup_weighted' column: {e}")
        raise
    
    return data



if __name__ == "__main__":
    # Example usage
    try:
        from src.data_loader import load_data
        from src.data_validator import handle_missing_values, keep_required_columns, convert_data_types, handle_duplicates
        df = load_data("notebook/dataset/movie_metadata.csv")
        log.info("Data loaded for feature engineering. Starting validation steps.")
       
        df = keep_required_columns(df)
        df = convert_data_types(df)
        df = handle_duplicates(df)
        df = handle_missing_values(df)
        log.info("Data validation completed successfully. Starting feature engineering steps.")
       
        df = make_consistent_string_format(df)
        df = create_soup_equal_weight(df)
        df = create_all_weighted_soups(df)
        print(df[['movie_title', 'soup_equal_weight', 'soup_overall', 'soup_genre', 'soup_director', 'soup_cast', 'soup_language']].head())
        log.info("Feature engineering completed successfully.")
    except Exception as e:
        log.error(f"Error in feature engineering: {e}")
        raise









