from src.data_loader import load_data
from src.data_validator import keep_required_columns, convert_data_types, handle_duplicates, handle_missing_values
from src.utils.config import REQUIRED_COLUMNS
from src.feature_engineering import make_consistent_string_format, create_soup_equal_weight, create_all_weighted_soups

data = load_data(r"C:\Users\ajiya\MovieRecommendationSystem\notebook\dataset\movie_metadata.csv")
data = keep_required_columns(data)
data = convert_data_types(data)
data = handle_duplicates(data)
data = handle_missing_values(data)
data = make_consistent_string_format(data)
data = create_soup_equal_weight(data)
data = create_all_weighted_soups(data)
