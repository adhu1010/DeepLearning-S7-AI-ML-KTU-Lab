import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications import VGG19
import numpy as np

# Force CPU
tf.config.set_visible_devices([], 'GPU')

# Load MNIST
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

# Use subset
x_train, y_train = x_train[:5000], y_train[:5000]
x_test, y_test = x_test[:1000], y_test[:1000]

# Preprocess: grayscale to RGB, resize to 32x32, normalize
x_train = np.repeat(x_train[..., np.newaxis], 3, axis=-1)
x_test = np.repeat(x_test[..., np.newaxis], 3, axis=-1)
x_train = tf.image.resize(x_train, (32, 32))
x_test = tf.image.resize(x_test, (32, 32))
x_train = keras.applications.vgg19.preprocess_input(x_train)
x_test = keras.applications.vgg19.preprocess_input(x_test)

# One-hot labels
y_train = keras.utils.to_categorical(y_train, 10)
y_test = keras.utils.to_categorical(y_test, 10)

# Model: VGG19 base + custom head
base = VGG19(input_shape=(32, 32, 3), include_top=False, weights='imagenet', pooling='avg')
base.trainable = False  # Freeze

model = keras.Sequential([
    base,
    keras.layers.Dense(128, activation='relu'),
    keras.layers.Dropout(0.5),
    keras.layers.Dense(10, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Train
model.fit(x_train, y_train, epochs=5, batch_size=32, validation_split=0.2, verbose=1)

# Test
loss, acc = model.evaluate(x_test, y_test, verbose=0)
print(f"Test Accuracy: {acc:.4f}")