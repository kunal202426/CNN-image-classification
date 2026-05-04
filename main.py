import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np

# dummy dataset (replace later)
x_train = np.random.rand(100, 28, 28, 1)
y_train = np.random.randint(0, 10, 100)

model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
    layers.MaxPooling2D((2,2)),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(10, activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

model.fit(x_train, y_train, epochs=1)

print("Training complete")
