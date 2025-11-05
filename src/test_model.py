import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import os

def load_and_preprocess_image(image_path, target_size=(128, 128)):
    """
    Load and preprocess a single image for prediction
    """
    img = load_img(image_path, target_size=target_size, color_mode='grayscale')
    img_array = img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
    img_array = img_array / 255.0  # Normalize
    return img_array

def predict_tumor(image_path, model_path='model/brain_tumor_model.h5'):
    """
    Predict whether the brain MRI image contains a tumor
    Args:
        image_path: Path to the input image
        model_path: Path to the trained model
    Returns:
        prediction: Boolean indicating tumor presence
        confidence: Confidence score of the prediction
    """
    # Load the trained model
    model = load_model(model_path)
    
    # Preprocess the image
    processed_image = load_and_preprocess_image(image_path)
    
    # Make prediction
    prediction_score = model.predict(processed_image)[0][0]
    
    # Convert to binary prediction
    prediction = prediction_score > 0.5
    confidence = prediction_score if prediction else 1 - prediction_score
    
    return prediction, confidence

def main():
    # Example usage
    image_path = input("Enter the path to the brain MRI image: ")
    
    if not os.path.exists(image_path):
        print("Error: Image file not found!")
        return
    
    try:
        prediction, confidence = predict_tumor(image_path)
        result = "Tumor detected" if prediction else "No tumor detected"
        print(f"\nResult: {result}")
        print(f"Confidence: {confidence:.2%}")
    except Exception as e:
        print(f"Error during prediction: {str(e)}")

if __name__ == "__main__":
    main()