"""
Cats vs Dogs Image Classification using CNN
A minimal, clean implementation for fast training and learning
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# TensorFlow/Keras imports
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ============================================================================
# CONFIGURATION
# ============================================================================

# Dataset paths - adjust these to match your local structure
DATASET_PATH = Path("kagglecatsanddogs_5340/PetImages")
CAT_DIR = DATASET_PATH / "Cat"
DOG_DIR = DATASET_PATH / "Dog"

# Training parameters
IMG_SIZE = 224  # ResNet standard size, good balance between detail and speed
BATCH_SIZE = 32
EPOCHS = 10
VALIDATION_SPLIT = 0.2  # 20% for validation, 80% for training
MAX_IMAGES_PER_CLASS = 1000  # Limit dataset for fast training

# ============================================================================
# STEP 1: DATA LOADING AND PREPROCESSING
# ============================================================================

def load_and_prepare_data():
    """
    Load images from disk and prepare them for training.
    
    WHY THIS MATTERS:
    - Images need to be in memory as arrays for the model to process
    - Resizing ensures consistent input dimensions (224x224)
    - Normalization (dividing by 255) scales pixel values to [0,1]
      This helps the model train faster and more stably
    - Labels (0=cat, 1=dog) are what we're trying to predict
    """
    
    images = []
    labels = []
    
    print("Loading cat images...")
    # Load cat images (label = 0)
    cat_files = list(CAT_DIR.glob("*.jpg"))[:MAX_IMAGES_PER_CLASS]
    for img_path in cat_files:
        try:
            # Read image file
            img = tf.io.read_file(str(img_path))
            # Decode JPEG
            img = tf.image.decode_jpeg(img, channels=3)
            # Resize to 224x224
            img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))
            # Normalize to [0, 1] by dividing by 255
            img = img / 255.0
            
            images.append(img.numpy())
            labels.append(0)  # 0 = cat
        except Exception as e:
            # Skip corrupted images
            continue
    
    print(f"Loaded {len([l for l in labels if l == 0])} cat images")
    
    print("Loading dog images...")
    # Load dog images (label = 1)
    dog_files = list(DOG_DIR.glob("*.jpg"))[:MAX_IMAGES_PER_CLASS]
    for img_path in dog_files:
        try:
            img = tf.io.read_file(str(img_path))
            img = tf.image.decode_jpeg(img, channels=3)
            img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))
            img = img / 255.0
            
            images.append(img.numpy())
            labels.append(1)  # 1 = dog
        except Exception as e:
            continue
    
    print(f"Loaded {len([l for l in labels if l == 1])} dog images")
    
    # Convert to numpy arrays
    images = np.array(images)
    labels = np.array(labels)
    
    print(f"\nTotal images loaded: {len(images)}")
    print(f"Image shape: {images[0].shape}")
    print(f"Label distribution: {np.bincount(labels)}")
    
    return images, labels


def create_data_generators(images, labels):
    """
    Create training and validation datasets with data augmentation.
    
    WHY DATA AUGMENTATION:
    - The model learns from limited examples (1000-2000 images)
    - Augmentation creates variations (flips, rotations) of existing images
    - This helps the model generalize better to new, unseen images
    - Reduces OVERFITTING (when model memorizes training data instead of learning patterns)
    """
    
    # Split data into training (80%) and validation (20%)
    split_idx = int(len(images) * (1 - VALIDATION_SPLIT))
    
    train_images = images[:split_idx]
    train_labels = labels[:split_idx]
    val_images = images[split_idx:]
    val_labels = labels[split_idx:]
    
    print(f"\nTraining samples: {len(train_images)}")
    print(f"Validation samples: {len(val_images)}")
    
    # Data augmentation for training data
    # WHY: Creates variations of images to prevent overfitting
    train_datagen = ImageDataGenerator(
        rotation_range=20,      # Random rotation up to 20 degrees
        horizontal_flip=True,   # Random horizontal flip
        zoom_range=0.2,         # Random zoom
        width_shift_range=0.2,  # Random horizontal shift
        height_shift_range=0.2  # Random vertical shift
    )
    
    # No augmentation for validation (we want to test on real data)
    val_datagen = ImageDataGenerator()
    
    # Create batches for efficient training
    train_dataset = train_datagen.flow(
        train_images, train_labels,
        batch_size=BATCH_SIZE,
        shuffle=True
    )
    
    val_dataset = val_datagen.flow(
        val_images, val_labels,
        batch_size=BATCH_SIZE,
        shuffle=False
    )
    
    return train_dataset, val_dataset


# ============================================================================
# STEP 2: BUILD THE CNN MODEL
# ============================================================================

def build_model():
    """
    Build a simple but effective CNN for image classification.
    
    WHAT EACH LAYER DOES:
    
    1. Conv2D (32 filters, 3x3):
       - Scans the image with 32 different "feature detectors"
       - Each detector learns to recognize patterns (edges, textures, etc.)
       - 3x3 means it looks at 3x3 pixel neighborhoods
    
    2. ReLU activation:
       - Adds non-linearity (allows model to learn complex patterns)
       - Removes negative values (keeps only positive activations)
    
    3. MaxPooling2D (2x2):
       - Reduces image size by taking the maximum value in each 2x2 region
       - WHY: Reduces computation, keeps important features, adds robustness
    
    4. Conv2D (64 filters, 3x3):
       - Second layer learns more complex patterns from first layer's features
       - More filters (64) = can detect more patterns
    
    5. ReLU + MaxPooling:
       - Same as before, further reduces size and complexity
    
    6. Flatten:
       - Converts 2D feature maps into 1D vector
       - Prepares data for dense layers
    
    7. Dense (128 units):
       - Fully connected layer that combines all features
       - Learns relationships between features
    
    8. Dropout (0.5):
       - Randomly disables 50% of neurons during training
       - WHY: Prevents overfitting by forcing network to learn redundant representations
    
    9. Dense (1 unit) + Sigmoid:
       - Output layer with 1 neuron for binary classification
       - Sigmoid outputs probability between 0 (cat) and 1 (dog)
    """
    
    model = keras.Sequential([
        # First convolutional block
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
        layers.MaxPooling2D((2, 2)),
        
        # Second convolutional block
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        # Third convolutional block (optional, adds more feature learning)
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        # Flatten and dense layers
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),  # Dropout to reduce overfitting
        
        # Output layer for binary classification
        layers.Dense(1, activation='sigmoid')  # Sigmoid for probability output
    ])
    
    return model


# ============================================================================
# STEP 3: COMPILE AND TRAIN
# ============================================================================

def train_model(model, train_dataset, val_dataset):
    """
    Compile and train the model.
    
    LOSS FUNCTION - Binary Crossentropy:
    - Used for binary classification (cat vs dog)
    - Measures how wrong the model's predictions are
    - Model tries to minimize this during training
    
    OPTIMIZER - Adam:
    - Adjusts model weights to reduce loss
    - Adaptive learning rate (learns faster at first, slower later)
    
    METRICS - Accuracy:
    - Percentage of correct predictions
    - Easy to understand and track progress
    """
    
    # Compile the model
    model.compile(
        loss='binary_crossentropy',  # For binary classification
        optimizer='adam',             # Adaptive learning rate optimizer
        metrics=['accuracy']          # Track accuracy during training
    )
    
    print("\nModel Summary:")
    model.summary()
    
    # Train the model
    print("\nTraining started...")
    history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=EPOCHS,
        verbose=1
    )
    
    return history


# ============================================================================
# STEP 4: VISUALIZATION AND EVALUATION
# ============================================================================

def plot_training_history(history):
    """
    Plot training and validation accuracy over epochs.
    
    WHAT TO LOOK FOR:
    - Both lines should go UP (improving accuracy)
    - Lines should stay CLOSE together (not overfitting)
    - If validation line goes DOWN while training goes UP = OVERFITTING
      (model memorized training data but doesn't generalize)
    """
    
    plt.figure(figsize=(10, 6))
    
    # Plot training accuracy
    plt.plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
    
    # Plot validation accuracy
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
    
    plt.title('Model Accuracy Over Epochs', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Accuracy', fontsize=12)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.ylim([0, 1])
    
    # Save the plot
    plt.savefig('training_history.png', dpi=150, bbox_inches='tight')
    print("\nPlot saved as 'training_history.png'")
    
    plt.show()


def evaluate_model(model, val_dataset):
    """
    Evaluate the model on validation data and print results.
    """
    
    print("\n" + "="*60)
    print("FINAL EVALUATION")
    print("="*60)
    
    loss, accuracy = model.evaluate(val_dataset, verbose=0)
    
    print(f"Validation Loss: {loss:.4f}")
    print(f"Validation Accuracy: {accuracy:.2%}")
    
    return accuracy


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    print("="*60)
    print("CATS VS DOGS IMAGE CLASSIFICATION")
    print("="*60)
    
    # Load and prepare data
    print("\n[STEP 1] Loading and preparing data...")
    images, labels = load_and_prepare_data()
    
    # Create data generators
    print("\n[STEP 2] Creating data generators...")
    train_dataset, val_dataset = create_data_generators(images, labels)
    
    # Build model
    print("\n[STEP 3] Building CNN model...")
    model = build_model()
    
    # Train model
    print("\n[STEP 4] Training model...")
    history = train_model(model, train_dataset, val_dataset)
    
    # Evaluate
    print("\n[STEP 5] Evaluating model...")
    final_accuracy = evaluate_model(model, val_dataset)
    
    # Visualize
    print("\n[STEP 6] Generating visualization...")
    plot_training_history(history)
    
    # Save model
    model.save('cats_dogs_model.h5')
    print("\nModel saved as 'cats_dogs_model.h5'")
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)


if __name__ == "__main__":
    main()
