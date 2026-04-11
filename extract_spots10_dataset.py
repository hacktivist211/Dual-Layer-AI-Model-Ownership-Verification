"""
SPOTS-10 Dataset Extraction Script
Downloads, loads, and saves the SPOTS-10 animal pattern dataset
"""

import gzip
import numpy as np
import struct
import os
from PIL import Image  # Ensure you have Pillow installed: pip install Pillow

class SPOT10Loader:
    """Loader class for SPOTS-10 dataset in MNIST-like format"""
    
    def __init__(self):
        pass
    
    @staticmethod
    def get_data(dataset_dir, kind='train'):
        """
        Load SPOTS-10 dataset from gzipped MNIST-like files
        
        Args:
            dataset_dir (str): Path to directory containing the dataset files
            kind (str): 'train' or 'test' - which dataset split to load
            
        Returns:
            tuple: (images, labels) as numpy arrays
        """
        labels_path = os.path.join(dataset_dir, f'{kind}-labels-idx1-ubyte.gz')
        images_path = os.path.join(dataset_dir, f'{kind}-images-idx3-ubyte.gz')
        
        # Load labels
        with gzip.open(labels_path, 'rb') as file:
            magic, size = struct.unpack(">II", file.read(8))
            if magic != 2049:
                raise ValueError(f'Magic number mismatch in labels, expected 2049, got {magic}')
            labels = np.frombuffer(file.read(), dtype=np.uint8)
        
        # Load images
        with gzip.open(images_path, 'rb') as file:
            magic, size, rows, cols = struct.unpack(">IIII", file.read(16))
            if magic != 2051:
                raise ValueError(f'Magic number mismatch in images, expected 2051, got {magic}')
            images = np.frombuffer(file.read(), dtype=np.uint8).reshape((size, rows, cols))
        
        return images, labels


def save_dataset_as_images(X, y, output_dir, split_name, categories):
    """
    Saves numpy arrays as PNG images in categorized folders.
    Format: output_dir/split_name/Category_Name/image.png
    """
    print(f"Saving {split_name} images to {output_dir}...")
    split_dir = os.path.join(output_dir, split_name)
    
    # Create category subdirectories
    for cat_id, cat_name in categories.items():
        # Replace spaces with underscores for safer folder names
        cat_dir = os.path.join(split_dir, cat_name.replace(" ", "_"))
        os.makedirs(cat_dir, exist_ok=True)
        
    # Save images
    for i, (img_array, label) in enumerate(zip(X, y)):
        cat_name = categories[label].replace(" ", "_")
        img_path = os.path.join(split_dir, cat_name, f"{cat_name}_{i:05d}.png")
        
        # Convert numpy array to PIL Image and save as grayscale ('L')
        img = Image.fromarray(img_array, mode='L')
        img.save(img_path)
        
    print(f"Finished saving {len(X)} images for the {split_name} set.\n")


def main():
    """Example usage of SPOT10Loader and saving utility"""
    
    # Input dataset directory
    dataset_dir = "/home/dheeraj/Documents/watermark_preprocessed/spots-10/dataset"
    
    # Output directory for the saved PNG images
    output_dir = "/home/dheeraj/Documents/watermark_preprocessed/spots-10/extracted_images"
    
    # Category mapping
    categories = {
        0: "Cheetah",
        1: "Deer",
        2: "Giraffe",
        3: "Hyena",
        4: "Jaguar",
        5: "Leopard",
        6: "Tapir Calf",
        7: "Tiger",
        8: "Whale Shark",
        9: "Zebra"
    }
    
    loader = SPOT10Loader()
    
    # --- Process Training Data ---
    print("Loading training dataset...")
    X_train, y_train = loader.get_data(dataset_dir=dataset_dir, kind='train')
    save_dataset_as_images(X_train, y_train, output_dir, 'train', categories)
    
    # --- Process Test Data ---
    print("Loading test dataset...")
    X_test, y_test = loader.get_data(dataset_dir=dataset_dir, kind='test')
    save_dataset_as_images(X_test, y_test, output_dir, 'test', categories)
    
    print("Dataset extraction and saving complete!")
    print(f"You can find your organized images at: {output_dir}")


if __name__ == "__main__":
    main()