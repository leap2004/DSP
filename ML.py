import tensorflow as tf
import numpy as np

# ❌ REMOVE all this on the VM:
# from google.colab import drive
# drive.mount('/content/drive', force_remount= True)

# ✅ NEW: load dataset from current folder (cats/ and dogs/ are inside here)
dataset = tf.keras.utils.image_dataset_from_directory(
    '.',                 # current directory = ~/DSP
    image_size=(224, 224),
    batch_size=32,
    shuffle=True,
    class_names=['cats', 'dogs']
)

print("Class names:", dataset.class_names)
print("Num classes:", len(dataset.class_names))
print("Class names:", dataset.class_names)
print("Number of classes:", len(dataset.class_names))


# Split dataset into train/val/test
ds_list = list(dataset)
total_batches = len(ds_list)
train_batches = int(0.7 * total_batches)
val_batches   = int(0.15 * total_batches)
test_batches  = int(0.15 * total_batches)

train_set = dataset.take(train_batches)
val_set   = dataset.skip(train_batches).take(val_batches)
test_set  = dataset.skip(train_batches + val_batches).take(test_batches)

# You actually don't need to resize again because image_size=(224,224)
# but if you want to keep your reshape step, it's still okay:
reshape = lambda x, y: (tf.image.resize(x, (224, 224)), y)

train_set = train_set.map(reshape)
val_set   = val_set.map(reshape)
test_set  = test_set.map(reshape)

model = tf.keras.Sequential([
    tf.keras.layers.Conv2D(32, (3,3), activation='relu', input_shape=(224, 224, 3)),
    tf.keras.layers.Conv2D(64, (3,3), activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D(2, 2),

    tf.keras.layers.Conv2D(64, (3,3), activation='relu'),
    tf.keras.layers.Conv2D(128, (3,3), activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D(2, 2),

    tf.keras.layers.Conv2D(128, (3,3), activation='relu'),
    tf.keras.layers.Conv2D(256, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2, 2),

    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(512, activation='relu'),
    tf.keras.layers.Dense(256, activation='relu'),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(2, activation='softmax')   # 2 classes: cats, dogs
])

model.summary()

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

fit = model.fit(train_set, validation_data=val_set, epochs=20)

print("Epoch number: ", fit.epoch, '\n')
print("Training accuracy: ", fit.history['accuracy'], '\n')
print("Validation accuracy: ", fit.history['val_accuracy'], '\n')
