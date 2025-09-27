import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models

# 1. Load dataset
train_dir = "dataset/train"
test_dir = "dataset/test"

datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

train_data = datagen.flow_from_directory(
    train_dir, target_size=(48,48), batch_size=32, color_mode="grayscale",
    class_mode="categorical", subset="training"
)

val_data = datagen.flow_from_directory(
    train_dir, target_size=(48,48), batch_size=32, color_mode="grayscale",
    class_mode="categorical", subset="validation"
)

test_data = datagen.flow_from_directory(
    test_dir, target_size=(48,48), batch_size=32, color_mode="grayscale",
    class_mode="categorical"
)

# 2. Build CNN model
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(48,48,1)),
    layers.MaxPooling2D((2,2)),

    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),

    layers.Conv2D(128, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(7, activation='softmax')  # 7 emotions
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# 3. Train model
history = model.fit(train_data, epochs=25, validation_data=val_data)

# 4. Save model
model.save("emotion_model.h5")

# 5. Test accuracy
test_loss, test_acc = model.evaluate(test_data)
print(f"✅ Test Accuracy: {test_acc:.2f}")
