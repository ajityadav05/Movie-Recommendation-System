import pandas as pd
import numpy as np
from src.utils.logger import get_logger
log = get_logger(__name__)

# columns to keep for movie recommendation
REQUIRED_COLUMNS = [
                'director_name',
                'actor_2_name',
                'gross',
                'genres',
                'actor_1_name',
                'movie_title',
                'actor_3_name',
                'plot_keywords',
                'language',
                'country',
                'content_rating',
                'budget',
                'title_year',
                'imdb_score'
            ]

# columns in the dataset with object data type
OBJECT_COLUMNS = [ 'director_name', 'actor_2_name', 'genres', 'actor_1_name','movie_title', 
                   'actor_3_name','plot_keywords', 'language', 'country', 'content_rating']

# columns in the dataset with float data type
FLOAT_COLUMNS = [ 'gross', 'budget','title_year','imdb_score']

DUPLICATE_STRATEGY = {
    'subset': ['movie_title', 'title_year'],  # Duplicates on these columns
    'keep': 'first'  # Keep first, drop rest
}

# Columns to fill with blank strings if missing
STRING_COLUMNS_MISSING = ['director_name', 'actor_1_name', 'actor_2_name', 'actor_3_name','plot_keywords']  
