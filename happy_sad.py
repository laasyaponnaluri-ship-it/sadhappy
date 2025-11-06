"""
TensorFlow/Keras CNN for Happy/Sad Classification
Optimized for small datasets (~1.5-2k images)
"""


import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import os


# Set seeds
tf.random.set_seed(42)
np.random.seed(42)


# Config
IMAGE_SIZE = (128, 128)
BATCH_SIZE = 16  # smaller batch for small dataset
EPOCHS = 30      # train longer
VALIDATION_SPLIT = 0.2


print("TensorFlow version:", tf.__version__)
print("GPU Available:", tf.config.list_physical_devices('GPU'))




def load_local_dataset(data_dir):
   print(f"\nLoading dataset from: {data_dir}")


   # Stronger augmentation for small dataset
   train_datagen = keras.preprocessing.image.ImageDataGenerator(
       rescale=1./255,
       validation_split=VALIDATION_SPLIT,
       rotation_range=30,
       width_shift_range=0.2,
       height_shift_range=0.2,
       shear_range=0.2,
       zoom_range=0.2,
       horizontal_flip=True,
       fill_mode='nearest'
   )


   val_datagen = keras.preprocessing.image.ImageDataGenerator(
       rescale=1./255,
       validation_split=VALIDATION_SPLIT
   )


   train_dataset = train_datagen.flow_from_directory(
       data_dir,
       target_size=IMAGE_SIZE,
       batch_size=BATCH_SIZE,
       class_mode='binary',
       subset='training',
       shuffle=True,
       seed=42
   )


   val_dataset = val_datagen.flow_from_directory(
       data_dir,
       target_size=IMAGE_SIZE,
       batch_size=BATCH_SIZE,
       class_mode='binary',
       subset='validation',
       shuffle=False,
       seed=42
   )


   print(f"Found {train_dataset.samples} training images")
   print(f"Found {val_dataset.samples} validation images")
   print(f"Class indices: {train_dataset.class_indices}")


   return train_dataset, val_dataset




def build_cnn_model(input_shape=(128, 128, 3)):
   print("\nBuilding CNN model...")


   model = keras.Sequential([
       layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
       layers.MaxPooling2D((2, 2)),
       layers.Dropout(0.2),


       layers.Conv2D(64, (3, 3), activation='relu'),
       layers.MaxPooling2D((2, 2)),
       layers.Dropout(0.2),


       layers.Conv2D(128, (3, 3), activation='relu'),
       layers.MaxPooling2D((2, 2)),
       layers.Dropout(0.3),


       layers.Flatten(),
       layers.Dense(256, activation='relu'),  # smaller dense layer
       layers.Dropout(0.5),


       layers.Dense(1, activation='sigmoid')
   ])


   model.compile(
       optimizer=keras.optimizers.Adam(learning_rate=1e-4),
       loss='binary_crossentropy',
       metrics=['accuracy']
   )


   model.summary()
   return model




def train_model(model, train_dataset, val_dataset):
   print("\nStarting training...")


   callbacks = [
       keras.callbacks.EarlyStopping(
           monitor='val_loss',
           patience=7,
           restore_best_weights=True
       ),
       keras.callbacks.ModelCheckpoint(
           'best_model.keras',
           monitor='val_accuracy',
           save_best_only=True,
           verbose=1
       )
   ]


   history = model.fit(
       train_dataset,
       epochs=EPOCHS,
       validation_data=val_dataset,
       callbacks=callbacks,
       verbose=1
   )
   return history




def evaluate_model(model, val_dataset):
   print("\nEvaluating model on validation set...")
   val_loss, val_accuracy = model.evaluate(val_dataset, verbose=1)
   print(f"\n{'='*50}")
   print(f"Validation Loss: {val_loss:.4f}")
   print(f"Validation Accuracy: {val_accuracy:.4f} ({val_accuracy*100:.2f}%)")
   print(f"{'='*50}\n")
   return val_loss, val_accuracy




def main():
   # Delete any existing model so training always starts fresh
   model_path = 'happy_sad_classifier_model.keras'
   if os.path.exists(model_path):
       os.remove(model_path)
       print(f"Deleted existing model: {model_path}")
  
   # Also delete .h5 version if it exists
   if os.path.exists("happy_sad_classifier_model.h5"):
       os.remove("happy_sad_classifier_model.h5")
       print("Deleted existing model: happy_sad_classifier_model.h5")
  
   # Delete best model checkpoint if it exists
   if os.path.exists("best_model.keras"):
       os.remove("best_model.keras")
       print("Deleted existing checkpoint: best_model.keras")
  
   if os.path.exists("best_model.h5"):
       os.remove("best_model.h5")
       print("Deleted existing checkpoint: best_model.h5")
  
   data_dir = 'data/happy_sad_faces'


   if not os.path.exists(data_dir):
       print(f"Dataset directory not found at {data_dir}")
       return


   train_dataset, val_dataset = load_local_dataset(data_dir)


   print("Building a new CNN model...")
   model = build_cnn_model(input_shape=(*IMAGE_SIZE, 3))


   train_model(model, train_dataset, val_dataset)
   evaluate_model(model, val_dataset)


   model.save(model_path)
   print(f"Model saved as '{model_path}'")




if __name__ == "__main__":
   main()



