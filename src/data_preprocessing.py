import os
import numpy as np
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from sklearn.model_selection import train_test_split

def load_dataset(data_dir, img_size=(128, 128)):
    """
    Load and preprocess images from the dataset directory
    Args:
        data_dir: Path to dataset directory containing 'yes' and 'no' subdirectories
        img_size: Tuple of (height, width) to resize images to
    Returns:
        X: Array of preprocessed images
        y: Array of labels (1 for tumor, 0 for no tumor)
    """
    images = []
    labels = []
    
    # Load tumor images (yes)
    tumor_dir = os.path.join(data_dir, 'yes')
    for img_name in os.listdir(tumor_dir):
        img_path = os.path.join(tumor_dir, img_name)
        img = load_img(img_path, target_size=img_size, color_mode='grayscale')
        img_array = img_to_array(img)
        images.append(img_array)
        labels.append(1)
    
    # Load non-tumor images (no)
    no_tumor_dir = os.path.join(data_dir, 'no')
    for img_name in os.listdir(no_tumor_dir):
        img_path = os.path.join(no_tumor_dir, img_name)
        img = load_img(img_path, target_size=img_size, color_mode='grayscale')
        img_array = img_to_array(img)
        images.append(img_array)
        labels.append(0)
    
    # Convert to numpy arrays
    X = np.array(images)
    y = np.array(labels)
    
    # Normalize pixel values
    X = X / 255.0
    
    return X, y

def split_dataset(X, y, test_size=0.2, validation_size=0.2):
    """
    Split dataset into training, validation and test sets
    """
    # First split: separate test set
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    
    # Second split: separate validation set from training set
    val_size = validation_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=val_size, random_state=42, stratify=y_train_val
    )
    
    return X_train, X_val, X_test, y_train, y_val, y_test