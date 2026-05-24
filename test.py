print("Testing import of recommendation_engine...")

try:
    print("Before import - main.py exists")
    import os
    print(f"main.py exists: {os.path.exists('main.py')}")
    
    print("\nImporting recommendation_engine...")
    from src.models.recommendation_engine import train_recommendation_pipeline
    
    print("After import - main.py exists")
    print(f"main.py exists: {os.path.exists('main.py')}")
    
except Exception as e:
    print(f"ERROR: {e}")
    import traceback
    traceback.print_exc()