import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import os

def setup_plots():
    """Configure matplotlib plot settings"""
    plt.style.use('seaborn')
    plt.rcParams['figure.figsize'] = (10, 6)
    plt.rcParams['font.size'] = 12

def plot_training_history(history, save_path='results/accuracy_plot.png'):
    """
    Plot and save training history
    Args:
        history: Keras training history
        save_path: Path to save the plot
    """
    plt.figure(figsize=(12, 5))
    
    # Plot accuracy
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Training')
    plt.plot(history.history['val_accuracy'], label='Validation')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    
    # Plot loss
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Training')
    plt.plot(history.history['val_loss'], label='Validation')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_confusion_matrix(y_true, y_pred, save_path='results/confusion_matrix.png'):
    """Plot and save confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig(save_path)
    plt.close()

def print_model_evaluation(y_true, y_pred):
    """Print detailed model evaluation metrics"""
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=['No Tumor', 'Tumor']))
    
    # Calculate and print additional metrics
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)
    
    print("\nAdditional Metrics:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Sensitivity (True Positive Rate): {sensitivity:.4f}")
    print(f"Specificity (True Negative Rate): {specificity:.4f}")

def save_predictions_report(predictions, image_paths, save_path='results/predictions.txt'):
    """Save prediction results to a file"""
    with open(save_path, 'w') as f:
        f.write("Brain Tumor Detection - Prediction Results\n")
        f.write("=" * 50 + "\n\n")
        
        for pred, img_path in zip(predictions, image_paths):
            result = "Tumor Detected" if pred > 0.5 else "No Tumor Detected"
            confidence = pred if pred > 0.5 else 1 - pred
            f.write(f"Image: {os.path.basename(img_path)}\n")
            f.write(f"Result: {result}\n")
            f.write(f"Confidence: {confidence:.2%}\n")
            f.write("-" * 30 + "\n")