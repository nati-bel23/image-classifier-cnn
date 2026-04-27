"""
Test Model Performance - Evaluate the trained model on multiple cat and dog images
"""

import sys
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow import keras
from PIL import Image
import matplotlib.pyplot as plt
from collections import defaultdict

# Configuration
MODEL_PATH = "cats_dogs_model.h5"
IMG_SIZE = 224
DATASET_PATH = "kagglecatsanddogs_5340/PetImages"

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
        
        return prediction, label, confidence
    
    except Exception as e:
        return None, None, None

def test_category(model, category_path, true_label, num_samples=20):
    """
    Test model on images from a specific category
    
    Args:
        model: Trained model
        category_path: Path to category folder (Cat or Dog)
        true_label: True label ("Cat" or "Dog")
        num_samples: Number of images to test
    
    Returns:
        results: Dictionary with test results
    """
    
    results = {
        'correct': 0,
        'incorrect': 0,
        'errors': 0,
        'predictions': [],
        'confidences': []
    }
    
    # Get image files
    image_files = list(Path(category_path).glob("*.jpg"))[:num_samples]
    
    if not image_files:
        print(f"No images found in {category_path}")
        return results
    
    print(f"\nTesting {len(image_files)} {true_label} images...")
    
    for i, image_path in enumerate(image_files):
        prediction, predicted_label, confidence = predict_image(model, image_path)
        
        if predicted_label is None:
            results['errors'] += 1
            continue
        
        results['predictions'].append(predicted_label)
        results['confidences'].append(confidence)
        
        is_correct = predicted_label == true_label
        if is_correct:
            results['correct'] += 1
        else:
            results['incorrect'] += 1
        
        # Print progress
        status = "✓" if is_correct else "✗"
        print(f"  [{i+1}/{len(image_files)}] {status} {predicted_label} ({confidence:.1f}%)")
    
    return results

def print_summary(cat_results, dog_results):
    """Print performance summary"""
    
    total_correct = cat_results['correct'] + dog_results['correct']
    total_tested = (cat_results['correct'] + cat_results['incorrect'] + 
                   dog_results['correct'] + dog_results['incorrect'])
    
    if total_tested == 0:
        print("No valid predictions made.")
        return
    
    overall_accuracy = (total_correct / total_tested) * 100
    
    cat_accuracy = (cat_results['correct'] / (cat_results['correct'] + cat_results['incorrect']) * 100 
                   if (cat_results['correct'] + cat_results['incorrect']) > 0 else 0)
    dog_accuracy = (dog_results['correct'] / (dog_results['correct'] + dog_results['incorrect']) * 100 
                   if (dog_results['correct'] + dog_results['incorrect']) > 0 else 0)
    
    print("\n" + "="*70)
    print("MODEL PERFORMANCE SUMMARY")
    print("="*70)
    print(f"\nCat Classification:")
    print(f"  Correct: {cat_results['correct']}")
    print(f"  Incorrect: {cat_results['incorrect']}")
    print(f"  Accuracy: {cat_accuracy:.1f}%")
    print(f"  Avg Confidence: {np.mean(cat_results['confidences']):.1f}%" if cat_results['confidences'] else "  N/A")
    
    print(f"\nDog Classification:")
    print(f"  Correct: {dog_results['correct']}")
    print(f"  Incorrect: {dog_results['incorrect']}")
    print(f"  Accuracy: {dog_accuracy:.1f}%")
    print(f"  Avg Confidence: {np.mean(dog_results['confidences']):.1f}%" if dog_results['confidences'] else "  N/A")
    
    print(f"\nOverall Performance:")
    print(f"  Total Correct: {total_correct}/{total_tested}")
    print(f"  Overall Accuracy: {overall_accuracy:.1f}%")
    print("="*70)

def plot_results(cat_results, dog_results):
    """Create visualization of results"""
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Accuracy comparison
    categories = ['Cats', 'Dogs']
    cat_acc = (cat_results['correct'] / (cat_results['correct'] + cat_results['incorrect']) * 100 
              if (cat_results['correct'] + cat_results['incorrect']) > 0 else 0)
    dog_acc = (dog_results['correct'] / (dog_results['correct'] + dog_results['incorrect']) * 100 
              if (dog_results['correct'] + dog_results['incorrect']) > 0 else 0)
    accuracies = [cat_acc, dog_acc]
    
    axes[0].bar(categories, accuracies, color=['#FF6B6B', '#4ECDC4'])
    axes[0].set_ylabel('Accuracy (%)', fontsize=12)
    axes[0].set_title('Classification Accuracy by Category', fontsize=14, fontweight='bold')
    axes[0].set_ylim([0, 100])
    for i, v in enumerate(accuracies):
        axes[0].text(i, v + 2, f'{v:.1f}%', ha='center', fontweight='bold')
    
    # Confidence distribution
    all_confidences = cat_results['confidences'] + dog_results['confidences']
    axes[1].hist(all_confidences, bins=20, color='#95E1D3', edgecolor='black')
    axes[1].set_xlabel('Confidence (%)', fontsize=12)
    axes[1].set_ylabel('Frequency', fontsize=12)
    axes[1].set_title('Prediction Confidence Distribution', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('model_performance_results.png', dpi=150, bbox_inches='tight')
    print("\nPerformance chart saved as 'model_performance_results.png'")
    plt.show()

def main():
    """Main testing function"""
    
    print("="*70)
    print("CATS VS DOGS MODEL PERFORMANCE TEST")
    print("="*70)
    
    # Load model
    print("\nLoading model...")
    model = load_model()
    print("Model loaded successfully!")
    
    # Test on cat images
    cat_path = Path(DATASET_PATH) / "Cat"
    cat_results = test_category(model, cat_path, "Cat", num_samples=30)
    
    # Test on dog images
    dog_path = Path(DATASET_PATH) / "Dog"
    dog_results = test_category(model, dog_path, "Dog", num_samples=30)
    
    # Print summary
    print_summary(cat_results, dog_results)
    
    # Plot results
    plot_results(cat_results, dog_results)

if __name__ == "__main__":
    main()
