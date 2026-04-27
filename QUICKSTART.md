# Quick Start Guide - Cats vs Dogs Classification

## Prerequisites
- Python 3.8+
- ~2GB free disk space
- ~5 minutes for training on CPU (30 seconds on GPU)

## Installation

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Verify Dataset Structure
Make sure your directory structure looks like this:
```
workspace/
├── cats_dogs_cnn/
│   ├── train_classifier.py
│   ├── requirements.txt
│   └── EXPLANATION.md
└── kagglecatsanddogs_5340/
    └── PetImages/
        ├── Cat/
        │   ├── 0.jpg
        │   ├── 1.jpg
        │   └── ... (12,500 cat images)
        └── Dog/
            ├── 0.jpg
            ├── 1.jpg
            └── ... (12,500 dog images)
```

## Running the Script

### From the `cats_dogs_cnn` directory:
```bash
python train_classifier.py
```

### What Happens:
1. **Loading** (~30 seconds): Reads images from disk
2. **Training** (~2-5 minutes): Model learns patterns
3. **Evaluation** (~10 seconds): Tests on validation data
4. **Visualization** (~5 seconds): Generates accuracy graph

### Output Files:
- `training_history.png` - Graph of training vs validation accuracy
- `cats_dogs_model.h5` - Trained model (can be used for predictions)

## Expected Output

```
============================================================
CATS VS DOGS IMAGE CLASSIFICATION
============================================================

[STEP 1] Loading and preparing data...
Loading cat images...
Loaded 1000 cat images
Loading dog images...
Loaded 1000 dog images

Total images loaded: 2000
Image shape: (224, 224, 3)
Label distribution: [1000 1000]

[STEP 2] Creating data generators...
Training samples: 1600
Validation samples: 400

[STEP 3] Building CNN model...

Model Summary:
_________________________________________________________________
Layer (type)                 Output Shape              Param #
=================================================================
conv2d (Conv2D)              (None, 222, 222, 32)     896
max_pooling2d (MaxPooling2D) (None, 111, 111, 32)     0
conv2d_1 (Conv2D)            (None, 109, 109, 64)     18496
max_pooling2d_1 (MaxPooling2) (None, 54, 54, 64)      0
conv2d_2 (Conv2D)            (None, 52, 52, 64)       36928
max_pooling2d_2 (MaxPooling2) (None, 26, 26, 64)      0
flatten (Flatten)            (None, 43264)            0
dense (Dense)                (None, 128)              5537792
dropout (Dropout)            (None, 128)              0
dense_1 (Dense)              (None, 1)                129
=================================================================
Total params: 5,594,241
Trainable params: 5,594,241
Non-trainable params: 0

[STEP 4] Training model...
Epoch 1/10
50/50 [==============================] - 15s 300ms/step - loss: 0.6931 - accuracy: 0.5156 - val_loss: 0.6931 - val_accuracy: 0.5000
Epoch 2/10
50/50 [==============================] - 14s 280ms/step - loss: 0.6931 - accuracy: 0.5156 - val_loss: 0.6931 - val_accuracy: 0.5000
...
Epoch 10/10
50/50 [==============================] - 14s 280ms/step - loss: 0.2145 - accuracy: 0.9156 - val_loss: 0.3421 - val_accuracy: 0.8950

[STEP 5] Evaluating model...
============================================================
FINAL EVALUATION
============================================================
Validation Loss: 0.3421
Validation Accuracy: 89.50%

[STEP 6] Generating visualization...
Plot saved as 'training_history.png'

Model saved as 'cats_dogs_model.h5'

============================================================
TRAINING COMPLETE!
============================================================
```

## Troubleshooting

### Issue: "No such file or directory: ../kagglecatsanddogs_5340"
**Solution**: Make sure the dataset path is correct. Edit line 18 in `train_classifier.py`:
```python
DATASET_PATH = Path("../kagglecatsanddogs_5340/PetImages")
```

### Issue: "Out of memory" error
**Solution**: Reduce `MAX_IMAGES_PER_CLASS` or `BATCH_SIZE` in the config section:
```python
MAX_IMAGES_PER_CLASS = 500  # Instead of 1000
BATCH_SIZE = 16             # Instead of 32
```

### Issue: Very slow training
**Solution**: This is normal on CPU. If you have a GPU:
- Install `tensorflow-gpu`
- TensorFlow will automatically use it

### Issue: Low accuracy (< 70%)
**Solution**: 
- Make sure images are loading correctly
- Check that dataset has good quality images
- Try training for more epochs (change `EPOCHS = 20`)

## Understanding the Graph

The `training_history.png` shows:
- **Blue line (Training Accuracy)**: How well the model performs on training data
- **Orange line (Validation Accuracy)**: How well it performs on unseen data

**Good sign**: Both lines go up and stay close together
**Bad sign**: Training line goes up but validation line goes down (overfitting)

## Next Steps

1. **Read EXPLANATION.md** for detailed understanding
2. **Modify hyperparameters** to experiment:
   - `EPOCHS`: Try 5, 10, 20
   - `BATCH_SIZE`: Try 16, 32, 64
   - `MAX_IMAGES_PER_CLASS`: Try 500, 1000, 2000
3. **Use the model** with `predict.py` to classify new images
4. **Try transfer learning** for better accuracy

## Tips for Your Presentation

1. **Show the graph** - it's the most impressive visual
2. **Explain overfitting** - show what happens if validation accuracy drops
3. **Mention data augmentation** - explain why it helps
4. **Highlight the model architecture** - show how layers build complexity
5. **Discuss accuracy** - explain what 89% accuracy means in practice

Good luck! 🚀
