import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# Load the MNIST handwritten digit dataset
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Normalize pixel values
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Build the neural network model
model = tf.keras.Sequential([
    tf.keras.layers.Flatten(input_shape=(28, 28)),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(10, activation="softmax")
])

# Compile the model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Train the model
print("Training the model...")
model.fit(
    x_train,
    y_train,
    epochs=5,
    validation_split=0.1
)

# Evaluate the model
test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)

print("\n======================================")
print("   HANDWRITTEN CHARACTER RECOGNITION")
print("======================================")
print(f"Test Accuracy: {test_accuracy:.2f}")
print("======================================")

# Predict a test image
index = 0
prediction = model.predict(x_test[index:index + 1], verbose=0)
predicted_digit = np.argmax(prediction)

print(f"Actual Digit    : {y_test[index]}")
print(f"Predicted Digit : {predicted_digit}")

# Display the test image
plt.imshow(x_test[index], cmap="gray")
plt.title(f"Actual: {y_test[index]} | Predicted: {predicted_digit}")
plt.axis("off")
plt.show()