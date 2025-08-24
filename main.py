import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # Disable GPU usage (CPU only)

from src.data_loader import load_data
from src.preprocess import split_data
from src.model_custom_cnn import build_custom_cnn
from src.model_mobilenet import build_mobilenet
from src.evaluate import evaluate_model
from utils.visualization import plot_training_history

from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Parameters
input_shape = (64, 64, 3)
num_classes = 43
epochs = 5
batch_size = 16

# Load dataset
print("Loading dataset...")
print("Current directory:", os.getcwd())
print("Dataset folder exists:", os.path.exists("data/train"))

X, y = load_data("data/train", image_size=(64, 64), num_classes=num_classes)
print("Loaded data shapes:", X.shape, y.shape)

# Split data
print("Splitting data...")
X_train, X_val, y_train, y_val = split_data(X, y)
print("Train samples:", X_train.shape[0], "Validation samples:", X_val.shape[0])

# Build model (choose one)
# model = build_custom_cnn(input_shape, num_classes)
model = build_mobilenet(input_shape, num_classes)  # Uncomment to use MobileNet instead

# Compile model
model.compile(optimizer=Adam(), loss='categorical_crossentropy', metrics=['accuracy'])

# Data Augmentation
datagen = ImageDataGenerator(
    rotation_range=10,
    zoom_range=0.1,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1
)
datagen.fit(X_train)

# Train model
print("Training model...")
history = model.fit(
    datagen.flow(X_train, y_train, batch_size=batch_size),
    validation_data=(X_val, y_val),
    epochs=epochs,
    callbacks=[EarlyStopping(patience=2, restore_best_weights=True)]
)
print("Training completed.")

# Plot training history
plot_training_history(history)

# Evaluate model
print("Evaluating model...")
evaluate_model(model, X_val, y_val)

# Save model
output_path = "outputs/models/traffic_sign_model.h5"
os.makedirs(os.path.dirname(output_path), exist_ok=True)
model.save(output_path)
print("Model saved to:", output_path)
