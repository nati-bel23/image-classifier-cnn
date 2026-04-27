"""
Prediction script - Use the trained model to classify new images
"""

import sys
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow import keras
from PIL import Image
import matplotlib.pyplot as plt

# Configuration
MODEL_PATH = "cats_dogs_model.h5"
IMG_SIZE = 224

def load_model():
    """Load the trained model"""
    if not Path(MODEL_PATH).exists():
        print(f"Error: Model file '{MODEL_PATH}' not found.")
        print("Please run train_classifier.py first to train the model.")
        sys.exit(1)
    
    model = keras.models.load_model(MODEL_PATH)
    return model

def predict_image(model, image_path):
    """
    Predict whether an image is a cat or dog
    
    Args:
        model: Trained Keras model
        image_path: Path to image file
    
    Returns:
        prediction: Probability (0-1, where 0=cat, 1=dog)
        label: "Cat" or "Dog"
        confidence: Confidence percentage
    """
    
    try:
        # Load and preprocess image
        img = Image.open(image_path).convert('RGB')
        img = img.resize((IMG_SIZE, IMG_SIZE))
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        # Make prediction
        prediction = model.predict(img_array, verbose=0)[0][0]
        
        # Convert to label
        if prediction < 0.5:
            label = "Cat"
            confidence = (1 - prediction) * 100
        else:
            label = "Dog"
            confidence = prediction * 100
        
        return prediction, label, confidence, img
    
    except Exception as e:
        print(f"Error processing image: {e}")
        return None, None, None, None

def visualize_prediction(image, label, confidence, image_path):
    """Display the image with prediction"""
    
    plt.figure(figsize=(8, 6))
    plt.imshow(image)
    plt.title(f"Prediction: {label} ({confidence:.1f}% confident)", 
              fontsize=14, fontweight='bold')
    plt.axis('off')
    plt.tight_layout()
    
    # Save result
    output_path = Path(image_path).stem + "_prediction.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Result saved as '{output_path}'")
    
    plt.show()

def main():
    """Main prediction function"""
    
    # Check command line arguments
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path>")
        print("\nExample: python predict.py cat.jpg")
        print("\nThis script will classify the image as either a cat or dog.")
        sys.exit(1)
    
    image_path = sys.argv[1]
    
    # Check if file exists
    if not Path(image_path).exists():
        print(f"Error: Image file '{image_path}' not found.")
        sys.exit(1)
    
    print("="*60)
    print("CATS VS DOGS PREDICTION")
    print("="*60)
    
    # Load model
    print("\nLoading model...")
    model = load_model()
    
    # Make prediction
    print(f"Analyzing image: {image_path}")
    prediction, label, confidence, img = predict_image(model, image_path)
    
    if label is None:
        sys.exit(1)
    
    # Print results
    print("\n" + "="*60)
    print("RESULT")
    print("="*60)
    print(f"Classification: {label}")
    print(f"Confidence: {confidence:.1f}%")
    print(f"Raw prediction: {prediction:.4f}")
    print("="*60)
    
    # Visualize
    visualize_prediction(img, label, confidence, image_path)

if __name__ == "__main__":
    main()
