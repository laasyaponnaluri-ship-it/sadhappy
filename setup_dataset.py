"""
Helper script to create the dataset directory structure.
Run this script to create the necessary folders for your happy/sad face images.
"""

import os
from pathlib import Path

def create_dataset_structure():
    """Create the dataset directory structure."""
    base_dir = Path('data/happy_sad_faces')
    
    # Create directories
    happy_dir = base_dir / 'happy'
    sad_dir = base_dir / 'sad'
    
    # Create directories if they don't exist
    happy_dir.mkdir(parents=True, exist_ok=True)
    sad_dir.mkdir(parents=True, exist_ok=True)
    
    print("Dataset directory structure created successfully!")
    print(f"\nPlace your happy face images in: {happy_dir.absolute()}")
    print(f"Place your sad face images in: {sad_dir.absolute()}")
    print("\nAfter adding your images, run: python happy_sad_classifier.py")

if __name__ == "__main__":
    create_dataset_structure()