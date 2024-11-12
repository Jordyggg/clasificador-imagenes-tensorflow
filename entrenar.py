#!/usr/bin/env python3
"""
Clasificador de Imágenes - TensorFlow/Keras
Autor: Jordy Garzón
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt

class ClasificadorImagenes:
    def __init__(self):
        self.modelo = None
        self.historia = None
        self.clases = [
            'avión', 'automóvil', 'pájaro', 'gato', 'ciervo',
            'perro', 'rana', 'caballo', 'barco', 'camión'
        ]
    
    def crear_modelo(self):
        """Crea la arquitectura CNN"""
        modelo = keras.Sequential([
            # Primera capa convolucional
            layers.Conv2D(32, (3, 3), activation='relu', 
                         input_shape=(32, 32, 3)),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            
            # Segunda capa convolucional
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            
            # Tercera capa convolucional
            layers.Conv2D(128, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            
            # Capas densas
            layers.Flatten(),
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(10, activation='softmax')
        ])
        
        modelo.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.modelo = modelo
        return modelo
    
    def entrenar(self, X_train, y_train, X_val, y_val, epochs=10):
        """Entrena el modelo"""
        if self.modelo is None:
            self.crear_modelo()
        
        # Data augmentation
        datagen = keras.preprocessing.image.ImageDataGenerator(
            rotation_range=15,
            width_shift_range=0.1,
            height_shift_range=0.1,
            horizontal_flip=True
        )
        
        datagen.fit(X_train)
        
        self.historia = self.modelo.fit(
            datagen.flow(X_train, y_train, batch_size=64),
            validation_data=(X_val, y_val),
            epochs=epochs,
            verbose=1
        )
        
        return self.historia
    
    def evaluar(self, X_test, y_test):
        """Evalúa el modelo"""
        loss, acc = self.modelo.evaluate(X_test, y_test, verbose=0)
        print(f"Precisión en test: {acc*100:.2f}%")
        return acc
    
    def predecir(self, imagen):
        """Predice la clase de una imagen"""
        if len(imagen.shape) == 3:
            imagen = np.expand_dims(imagen, axis=0)
        
        pred = self.modelo.predict(imagen, verbose=0)
        clase_idx = np.argmax(pred[0])
        confianza = pred[0][clase_idx]
        
        return {
            'clase': self.clases[clase_idx],
            'confianza': float(confianza),
            'todas_probabilidades': dict(zip(self.clases, pred[0]))
        }
    
    def guardar(self, ruta='modelo_clasificador.h5'):
        """Guarda el modelo"""
        self.modelo.save(ruta)
        print(f"Modelo guardado en {ruta}")
    
    def cargar(self, ruta='modelo_clasificador.h5'):
        """Carga un modelo guardado"""
        self.modelo = keras.models.load_model(ruta)
        print(f"Modelo cargado desde {ruta}")
    
    def visualizar_entrenamiento(self):
        """Visualiza el progreso del entrenamiento"""
        if self.historia is None:
            print("Primero entrena el modelo")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # Precisión
        ax1.plot(self.historia.history['accuracy'], label='Entrenamiento')
        ax1.plot(self.historia.history['val_accuracy'], label='Validación')
        ax1.set_title('Precisión del Modelo')
        ax1.set_xlabel('Época')
        ax1.set_ylabel('Precisión')
        ax1.legend()
        ax1.grid(True)
        
        # Pérdida
        ax2.plot(self.historia.history['loss'], label='Entrenamiento')
        ax2.plot(self.historia.history['val_loss'], label='Validación')
        ax2.set_title('Pérdida del Modelo')
        ax2.set_xlabel('Época')
        ax2.set_ylabel('Pérdida')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig('entrenamiento.png')
        plt.show()

def main():
    print("="*60)
    print("CLASIFICADOR DE IMÁGENES - TENSORFLOW/KERAS")
    print("="*60)
    
    # Cargar CIFAR-10
    (X_train, y_train), (X_test, y_test) = keras.datasets.cifar10.load_data()
    
    # Normalizar
    X_train = X_train.astype('float32') / 255.0
    X_test = X_test.astype('float32') / 255.0
    
    # Crear clasificador
    clasificador = ClasificadorImagenes()
    clasificador.crear_modelo()
    
    print("\nEntrenando modelo...")
    print("(Usando subset para demo rápida)")
    
    # Entrenar con subset
    clasificador.entrenar(
        X_train[:5000], y_train[:5000],
        X_test[:1000], y_test[:1000],
        epochs=5
    )
    
    # Evaluar
    print("\nEvaluando modelo...")
    clasificador.evaluar(X_test, y_test)
    
    # Guardar
    clasificador.guardar()
    
    # Visualizar
    clasificador.visualizar_entrenamiento()
    
    print("\n✅ Entrenamiento completado!")

if __name__ == "__main__":
    main()
