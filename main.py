import sys
import os

print("="*70)
print("STARTING TRAINING")
print("="*70)

try:
    print("\n[STEP 1] Importing modules...")
    from src.models.recommendation_engine import train_recommendation_pipeline
    print("[STEP 1] Import successful!")
    
    print("\n[STEP 2] Starting training pipeline...")
    print("Data file: notebook/dataset/movie_metadata.csv")
    print("This may take 15-30 minutes...\n")
    
    sys.stdout.flush()  # Force print
    os.system('cls')    # Clear screen
    
    result = train_recommendation_pipeline("notebook/dataset/movie_metadata.csv")
    
    print("\n" + "="*70)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("="*70)
    
except KeyboardInterrupt:
    print("\n\nTraining interrupted by user")
    sys.exit(1)
    
except Exception as e:
    print(f"\n\nERROR OCCURRED: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\nDone!")