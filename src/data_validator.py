import pandas as pd
import numpy as np
from src.utils.logger import get_logger
from src.utils.config import REQUIRED_COLUMNS, OBJECT_COLUMNS, FLOAT_COLUMNS, DUPLICATE_STRATEGY, STRING_COLUMNS_MISSING

log = get_logger(__name__)

def keep_required_columns(data: pd.DataFrame) -> pd.DataFrame:

    """
    Keep only required columns for movie recommendation.

    Args:
        data (pd.DataFrame): Raw movie data with all columns.

    Returns:
        pd.DataFrame: Movie data with only the required columns.
    """
    
    try:
        missing_columns = [col for col in REQUIRED_COLUMNS if col not in data.columns]
        if missing_columns:
            log.warning(f"Missing columns in data: {missing_columns}")
            raise ValueError(f"Data is missing required columns: {missing_columns}")
        data = data[REQUIRED_COLUMNS]
        log.info("Required columns kept for movie recommendation.")

    except ValueError as e:
        log.error(e)
        raise
    return data


def convert_data_types(data: pd.DataFrame) -> pd.DataFrame:

    """
    Convert data types of movie dataset columns.

    Args:
        data (pd.DataFrame): Movie data with required columns.

    Returns:
        pd.DataFrame: Movie data with converted data types.
    """

    
    try:
        
        # Convert object columns
        for col in OBJECT_COLUMNS:
            data[col] = data[col].astype('string')

        # Convert numeric columns
        for col in FLOAT_COLUMNS:
            data[col] = pd.to_numeric(data[col], errors='coerce')
        log.info("Data types converted successfully.")
            
    except Exception as e:
        log.error(f"Error converting data types: {e}")
        raise
    return data

def handle_duplicates(data: pd.DataFrame) -> pd.DataFrame:

    """
    Handle duplicate rows in movie dataset.

    Args:
        data (pd.DataFrame): Movie data with required columns and converted data types.

    Returns:
        pd.DataFrame: Movie data with duplicates removed.
    """
    try:
        initial_count = len(data)
        data = data.drop_duplicates(subset=DUPLICATE_STRATEGY['subset'], keep=DUPLICATE_STRATEGY['keep'])
        final_count = len(data)
        log.info(f"Removed {initial_count - final_count} duplicate rows.")
    except Exception as e:
        log.error(f"Error handling duplicates: {e}")
        raise
    return data



def fill_na_with_group_mode(df, group_col, target_col):

    # Create mapping of group -> mode
    group_mode = (
        df[df[target_col].notna()]
        .groupby(group_col)[target_col]
        .agg(lambda x: x.mode().iloc[0] if not x.mode().empty else np.nan)
    )

    # Fill missing values
    df[target_col] = df.apply(
        lambda row: (
            group_mode.get(row[group_col], np.nan)
            if pd.isna(row[target_col])
            else row[target_col]
        ),
        axis=1
    )

    return df




def fill_categorical_by_best_group(data, target_col, group_cols):

    # Skip if no missing values
    if data[target_col].isna().sum() == 0:
        return data

    # Measure reliability of each grouping column
    group_scores = {}

    for group_col in group_cols:

        temp = (
            data
            .dropna(subset=[group_col])
            .groupby(group_col)[target_col]
            .nunique()
        )

        score = len(temp[temp == 1]) / len(temp)

        group_scores[group_col] = score

    # Sort groups by reliability
    sorted_groups = sorted(
        group_scores,
        key=group_scores.get,
        reverse=True
    )

    # Fill sequentially
    for group_col in sorted_groups:

        data = fill_na_with_group_mode(
            data,
            group_col,
            target_col
        )

    # Final fallback = overall mode
    overall_mode = data[target_col].mode()

    if not overall_mode.empty:
        data[target_col] = data[target_col].fillna(
            overall_mode.iloc[0]
        )


    return data

def fill_numeric_column(data,target_col,group_cols):

    # Check missing values
    if data[target_col].isna().sum() == 0:
        return data

    # Create group medians
    group_medians = {
        col: data.groupby(col)[target_col].median()
        for col in group_cols
    }

    # Overall median fallback
    overall_median = data[target_col].median()

    # Fill function
    def fill_row(row):

        if pd.notna(row[target_col]):
            return row[target_col]

        values = []

        for col in group_cols:
            val = group_medians[col].get(row[col], np.nan)

            if pd.notna(val):
                values.append(val)

        if values:
            return np.mean(values)

        return overall_median

    # Apply filling
    data[target_col] = data.apply(fill_row, axis=1)
    data[target_col] = data[target_col].fillna(overall_median)

   

    return data

def handle_missing_values(data: pd.DataFrame) -> pd.DataFrame:

    """
    Handle missing values in movie dataset.

    Args:
        data (pd.DataFrame): Movie data with required columns, converted data types, and duplicates handled.

    Returns:
        pd.DataFrame: Movie data with missing values handled.
    """
    try:
        log.info(f"Starting missing value handling. Shape: {data.shape}")
        missing_values = data.isnull().sum()
        log.info(f"Missing values per column:\n{missing_values}")
        if missing_values['movie_title'] > 0:
            log.warning(f"Dropping {missing_values['movie_title']} rows with missing movie_title.")
            data = data.dropna(subset=['movie_title'])

        if missing_values['imdb_score'] > 0:
            log.warning(f"Dropping {missing_values['imdb_score']} rows with missing imdb_score.")
            data = data.dropna(subset=['imdb_score'])

        if missing_values['genres'] > 0:
            log.warning(f"Dropping {missing_values['genres']} rows with missing genres.")
            data = data.dropna(subset=['genres'])
        
        if missing_values['title_year'] > 0:
            log.warning(f"Filling {missing_values['title_year']} rows with blank title_year.")
            data['title_year'] = data['title_year'].fillna('').astype(str)

        if missing_values[STRING_COLUMNS_MISSING].sum() > 0:
            log.warning(f"Filling missing values in {STRING_COLUMNS_MISSING} columns with blank strings.")
            data[STRING_COLUMNS_MISSING] = data[STRING_COLUMNS_MISSING].fillna('')

        if missing_values['language'] > 0:
            data = fill_categorical_by_best_group(data, 'language', ['director_name', 'actor_1_name'])
            log.warning(f"Filling missing language values based on director_name and actor_1_name. If still missing, then based on overall mode. ")


        if missing_values['country'] > 0:
            data = fill_categorical_by_best_group(data, 'country', ['director_name', 'actor_1_name'])
            log.warning(f"Filling missing country values based on director_name and actor_1_name. If still missing, then based on overall mode. ")

        if missing_values['content_rating'] > 0:
            data = fill_categorical_by_best_group(data, 'content_rating', ['director_name', 'actor_1_name'])
            log.warning(f"Filling missing content_rating values based on director_name and actor_1_name. If still missing, then based on overall mode. ")

        if missing_values['gross'] > 0:
            data = fill_numeric_column(data,'gross',['director_name', 'actor_1_name'])
            log.warning(f"Filling missing gross values based on director_name and actor_1_name. If still missing, then based on overall median. ")
        
        if missing_values['budget'] > 0:
            data = fill_numeric_column(data,'budget',['director_name', 'actor_1_name'])
            log.warning(f"Filling missing budget values based on director_name and actor_1_name. If still missing, then based on overall median. ")

    except Exception as e:
        log.error(f"Error handling missing values: {e}")
        raise
     
    final_missing = data.isnull().sum().sum()
    log.info(f"Completed. Final shape: {data.shape}, Remaining nulls: {final_missing}")

    return data


if __name__ == "__main__":
    # Example usage
    try:
        from src.data_loader import load_data
        df = load_data("notebook/dataset/movie_metadata.csv")
        log.info("Data loaded for validation. Starting validation steps.")
        df = keep_required_columns(df)
        df = convert_data_types(df)
        df = handle_duplicates(df)
        df = handle_missing_values(df)
        print(df.head())
        log.info("Data validation completed successfully.")
    except Exception as e:
        log.error(f"Error validating data: {e}")
        raise
