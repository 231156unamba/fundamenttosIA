"""Clases necesarias para cargar los modelos guardados de la CNN David."""

import tensorflow as tf

SEMILLA = 42

@tf.keras.utils.register_keras_serializable(package="Cana")
class Aumentos(tf.keras.layers.Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.reflejar = tf.keras.layers.RandomFlip("horizontal", seed=SEMILLA)
        self.girar = tf.keras.layers.RandomRotation(0.02, fill_mode="constant", fill_value=210, seed=SEMILLA + 1)
        self.mover = tf.keras.layers.RandomTranslation(0.03, 0.03, fill_mode="constant", fill_value=210, seed=SEMILLA + 2)

    def call(self, entradas, training=False):
        x = self.reflejar(entradas, training=training)
        x = self.girar(x, training=training)
        return self.mover(x, training=training)

    def get_config(self):
        return super().get_config()


@tf.keras.utils.register_keras_serializable(package="Cana")
class ModeloDavid(tf.keras.Model):
    def __init__(self, usar_aumentos=True, **kwargs):
        super().__init__(**kwargs)
        self.usar_aumentos = usar_aumentos
        self.aumentos = Aumentos(name="aumentos")
        self.normalizar = tf.keras.layers.Rescaling(1.0 / 255)
        self.conv1 = tf.keras.layers.Conv2D(16, 3, padding="same", activation="relu")
        self.pool1 = tf.keras.layers.MaxPooling2D(2)
        self.conv2 = tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu")
        self.pool2 = tf.keras.layers.MaxPooling2D(2)
        self.conv3 = tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu")
        self.pool3 = tf.keras.layers.MaxPooling2D(2)
        self.promedio = tf.keras.layers.GlobalAveragePooling2D()
        self.oculta = tf.keras.layers.Dense(64, activation="relu")
        self.dropout = tf.keras.layers.Dropout(0.3)
        self.salida = tf.keras.layers.Dense(3, activation="softmax")

    def call(self, entradas, training=False):
        x = self.aumentos(entradas, training=training and self.usar_aumentos)
        x = self.normalizar(x)
        x = self.pool1(self.conv1(x))
        x = self.pool2(self.conv2(x))
        x = self.pool3(self.conv3(x))
        x = self.promedio(x)
        x = self.oculta(x)
        x = self.dropout(x, training=training)
        return self.salida(x)

    def get_config(self):
        return {**super().get_config(), "usar_aumentos": self.usar_aumentos}

