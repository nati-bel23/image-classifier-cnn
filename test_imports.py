#!/usr/bin/env python
"""Test if imports work"""

print("Testing imports...")

try:
    print("Importing tensorflow...")
    import tensorflow as tf
    print(f"✓ TensorFlow {tf.__version__} imported successfully")
except Exception as e:
    print(f"✗ TensorFlow import failed: {e}")

try:
    print("Importing keras...")
    from tensorflow import keras
    print(f"✓ Keras imported successfully")
except Exception as e:
    print(f"✗ Keras import failed: {e}")

try:
    print("Importing matplotlib...")
    import matplotlib.pyplot as plt
    print(f"✓ Matplotlib imported successfully")
except Exception as e:
    print(f"✗ Matplotlib import failed: {e}")

try:
    print("Importing numpy...")
    import numpy as np
    print(f"✓ NumPy {np.__version__} imported successfully")
except Exception as e:
    print(f"✗ NumPy import failed: {e}")

print("\nAll imports tested!")
