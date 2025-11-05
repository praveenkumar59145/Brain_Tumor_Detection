import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
import matplotlib.pyplot as plt
import os

from data_preprocessing import load_dataset, split_dataset

def create_model(input_shape):
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(64, activation='relu'),
        Dropout(0.5),
        Dense(1, activation='sigmoid')
    ])
    return model

def train():
    # ✅ Load dataset (both yes & no)
    dataset_path = os.path.join("..", "dataset")
    X, y = load_dataset(dataset_path)

    # ✅ Split dataset
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(X, y)

    # ✅ Create model
    model = create_model(input_shape=(128, 128, 1))

    # ✅ Compile
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

    # ✅ Callbacks
    checkpoint = ModelCheckpoint('../model/brain_tumor_model.h5', monitor='val_accuracy', save_best_only=True, mode='max')
    early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

    # ✅ Train
    history = model.fit(
        X_train, y_train,
        epochs=20,
        batch_size=32,
        validation_data=(X_val, y_val),
        callbacks=[checkpoint, early_stopping]
    )

    # ✅ Save plot
    os.makedirs("../results", exist_ok=True)
    plt.figure(figsize=(8, 4))
    plt.plot(history.history['accuracy'], label='Train Acc')
    plt.plot(history.history['val_accuracy'], label='Val Acc')
    plt.title('Accuracy')
    plt.legend()
    plt.savefig('../results/accuracy_plot.png')
    plt.close()

    # ✅ Evaluate
    _, test_acc = model.evaluate(X_test, y_test)
    print(f"\n✅ Training Finished — Test Accuracy: {test_acc:.4f}")

if __name__ == "__main__":
    train()