# Cats vs Dogs Image Classification - Complete Project

A minimal, clean, and fully working CNN implementation for binary image classification. Perfect for learning and quick deployment.

## 📋 Project Overview

This project implements a Convolutional Neural Network (CNN) to classify images as either cats or dogs. It's designed to:
- ✅ Run on a standard laptop (CPU or GPU)
- ✅ Complete training in 2-5 minutes
- ✅ Achieve 85-95% validation accuracy
- ✅ Teach you how CNNs work
- ✅ Provide a working model for predictions

## 📁 Project Structure

```
cats_dogs_cnn/
├── train_classifier.py      # Main training script (300 lines, fully commented)
├── predict.py               # Use trained model on new images
├── requirements.txt         # Python dependencies
├── README.md               # This file
├── QUICKSTART.md           # Step-by-step setup guide
├── EXPLANATION.md          # Detailed technical explanation
└── config.py               # (Optional) Configuration file
```

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Training
```bash
python train_classifier.py
```

### 3. View Results
- Check `training_history.png` for accuracy graph
- Model saved as `cats_dogs_model.h5`

### 4. Make Predictions
```bash
python predict.py path/to/image.jpg
```

## 📊 What You Get

### Training Output
- **Model Summary**: Shows architecture and parameter count
- **Training Progress**: Accuracy improving each epoch
- **Final Accuracy**: Validation performance on unseen data
- **Visualization**: Graph showing training vs validation accuracy

### Files Generated
- `training_history.png` - Accuracy graph
- `cats_dogs_model.h5` - Trained model (can be loaded later)
- `*_prediction.png` - Prediction results (when using predict.py)

## 🧠 Model Architecture

```
Input (224×224×3)
    ↓
Conv2D (32 filters) → ReLU → MaxPooling
    ↓
Conv2D (64 filters) → ReLU → MaxPooling
    ↓
Conv2D (64 filters) → ReLU → MaxPooling
    ↓
Flatten
    ↓
Dense (128) → ReLU → Dropout (0.5)
    ↓
Dense (1) → Sigmoid
    ↓
Output (0=Cat, 1=Dog)
```

**Total Parameters**: ~5.6 million (small enough for fast training)

## 📈 Expected Results

| Metric | Value |
|--------|-------|
| Training Time | 2-5 min (CPU), 30 sec (GPU) |
| Training Accuracy | 90-98% |
| Validation Accuracy | 85-95% |
| Model Size | ~21 MB |
| Images Used | ~2000 (1000 cats, 1000 dogs) |

## 🔧 Configuration

Edit these values in `train_classifier.py` to customize:

```python
IMG_SIZE = 224              # Image resolution
BATCH_SIZE = 32             # Images per batch
EPOCHS = 10                 # Training iterations
VALIDATION_SPLIT = 0.2      # 20% validation, 80% training
MAX_IMAGES_PER_CLASS = 1000 # Limit dataset size
```

## 📚 Key Concepts

### Data Preprocessing
- **Resizing**: All images → 224×224 (consistent input)
- **Normalization**: Pixel values 0-255 → 0-1 (faster training)
- **Augmentation**: Random flips, rotations, zooms (prevents overfitting)

### CNN Layers
- **Conv2D**: Learns visual patterns (edges, textures, shapes)
- **MaxPooling**: Reduces size, keeps important features
- **Dropout**: Prevents overfitting by randomly disabling neurons
- **Dense**: Combines features for final classification

### Training
- **Loss Function**: Binary Crossentropy (for 2-class classification)
- **Optimizer**: Adam (adaptive learning rate)
- **Metrics**: Accuracy (% correct predictions)

### Overfitting Prevention
1. **Data Augmentation**: Creates variations of images
2. **Dropout**: Randomly disables neurons
3. **Validation Monitoring**: Tracks performance on unseen data
4. **Limited Epochs**: Stops before memorization

## 📖 Documentation

- **QUICKSTART.md** - Setup and running instructions
- **EXPLANATION.md** - Detailed technical explanation (presentation-ready)
- **Code Comments** - Inline explanations in train_classifier.py

## 🎯 Understanding the Graph

The `training_history.png` shows two lines:

**Healthy Training** (What You Want):
```
Both lines go UP ↑
Lines stay CLOSE together
Final accuracy: 85-95%
```

**Overfitting** (What to Avoid):
```
Training line: ↑ (keeps improving)
Validation line: ↓ (gets worse)
Large GAP between lines
```

## 🔍 Troubleshooting

### "No such file or directory" error
- Check dataset path in line 18 of `train_classifier.py`
- Ensure `kagglecatsanddogs_5340/PetImages/` exists

### Out of memory error
- Reduce `MAX_IMAGES_PER_CLASS` to 500
- Reduce `BATCH_SIZE` to 16

### Very slow training
- This is normal on CPU
- Install GPU support for 10x speedup
- Or reduce `MAX_IMAGES_PER_CLASS`

### Low accuracy (< 70%)
- Check image quality
- Train for more epochs
- Increase data augmentation

## 💡 Tips for Presentation

1. **Show the graph** - Most impressive visual
2. **Explain overfitting** - Why validation accuracy matters
3. **Discuss data augmentation** - Why we create variations
4. **Highlight architecture** - How layers build complexity
5. **Mention accuracy** - What 89% means in practice

## 🚀 Next Steps

### Improve Accuracy
- Use **Transfer Learning** (pre-trained ResNet, VGG)
- Collect more data
- Tune hyperparameters
- Use ensemble methods

### Deploy Model
- Save as TensorFlow Lite for mobile
- Create web API with Flask/FastAPI
- Build web interface for predictions

### Advanced Topics
- Attention mechanisms
- Vision Transformers
- Multi-class classification
- Object detection

## 📝 Code Quality

- ✅ Fully commented (explains WHY, not just WHAT)
- ✅ Clean and minimal (no unnecessary complexity)
- ✅ Runnable without modification
- ✅ Error handling for corrupted images
- ✅ Organized into logical sections

## 🎓 Learning Outcomes

After running this project, you'll understand:
- How to load and preprocess image data
- How CNNs learn visual patterns through layers
- Why data augmentation prevents overfitting
- How to train and evaluate models
- How to detect overfitting from graphs
- How to make predictions on new images

## 📄 License

This project uses the Cats and Dogs dataset from Microsoft. See `CDLA-Permissive-2.0.pdf` for license details.

## ❓ FAQ

**Q: Can I use this on my own images?**
A: Yes! Use `predict.py` to classify any cat or dog image.

**Q: How do I improve accuracy?**
A: Try transfer learning, more data, or longer training.

**Q: Can I use this on GPU?**
A: Yes! Install `tensorflow-gpu` and it will automatically use your GPU.

**Q: How do I save and load the model?**
A: Model is automatically saved as `cats_dogs_model.h5`. Load with:
```python
from tensorflow import keras
model = keras.models.load_model('cats_dogs_model.h5')
```

**Q: What if I have unbalanced classes?**
A: The code handles this, but balanced data (1000 cats, 1000 dogs) is ideal.

---

**Ready to start?** See QUICKSTART.md for step-by-step instructions!

**Want to understand the details?** Read EXPLANATION.md for comprehensive technical explanation.

**Questions?** Check the code comments - they explain the reasoning behind each step.
