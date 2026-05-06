import tensorflow as tf
from tensorflow.keras import layers, Model
from typing import Tuple, Optional

class EEGNet(Model):
    """
    Lightweight CNN for EEG classification based on EEGNet architecture.
    Optimized for efficient training and deployment on edge devices.
    """
    
    def __init__(self, 
                 n_classes: int,
                 n_channels: int,
                 n_samples: int,
                 dropout_rate: float = 0.5,
                 kernel_length: int = 64,
                 F1: int = 8,
                 D: int = 2,
                 F2: int = 16,
                 **kwargs):
        """
        Initialize EEGNet
        
        Args:
            n_classes: Number of output classes
            n_channels: Number of EEG channels
            n_samples: Number of time samples
            dropout_rate: Dropout rate for regularization
            kernel_length: Length of temporal convolution kernel
            F1: Number of temporal filters
            D: Depth multiplier for depthwise convolution
            F2: Number of pointwise filters
        """
        super().__init__(**kwargs)
        
        # Block 1: Temporal convolution
        self.conv1 = layers.Conv2D(
            F1, (1, kernel_length), 
            padding='same', 
            use_bias=False,
            name='temporal_conv'
        )
        self.bn1 = layers.BatchNormalization(axis=1, name='bn1')
        
        # Depthwise convolution
        self.depthwise = layers.DepthwiseConv2D(
            (n_channels, 1),
            depth_multiplier=D,
            use_bias=False,
            depthwise_constraint=tf.keras.constraints.max_norm(1.0),
            name='depthwise_conv'
        )
        self.bn2 = layers.BatchNormalization(axis=1, name='bn2')
        self.activation1 = layers.Activation('elu', name='elu1')
        self.avg_pool1 = layers.AveragePooling2D((1, 4), name='avg_pool1')
        self.dropout1 = layers.Dropout(dropout_rate, name='dropout1')
        
        # Separable convolution
        self.sep_conv1 = layers.SeparableConv2D(
            F2, (1, 16),
            padding='same',
            use_bias=False,
            name='separable_conv1'
        )
        self.bn3 = layers.BatchNormalization(axis=1, name='bn3')
        self.activation2 = layers.Activation('elu', name='elu2')
        self.avg_pool2 = layers.AveragePooling2D((1, 8), name='avg_pool2')
        self.dropout2 = layers.Dropout(dropout_rate, name='dropout2')
        
        # Output
        self.flatten = layers.Flatten(name='flatten')
        self.dense = layers.Dense(n_classes, activation='softmax', name='output')
        
        # Store input shape for model building
        self.input_shape_ = (None, n_channels, n_samples, 1)
        
    def call(self, inputs, training=None):
        # Input shape: (batch_size, n_channels, n_samples, 1)
        x = self.conv1(inputs)
        x = self.bn1(x, training=training)
        
        # Depthwise convolution
        x = self.depthwise(x)
        x = self.bn2(x, training=training)
        x = self.activation1(x)
        x = self.avg_pool1(x)
        x = self.dropout1(x, training=training)
        
        # Separable convolution
        x = self.sep_conv1(x)
        x = self.bn3(x, training=training)
        x = self.activation2(x)
        x = self.avg_pool2(x)
        x = self.dropout2(x, training=training)
        
        # Output
        x = self.flatten(x)
        return self.dense(x)
    
    def get_config(self):
        """
        Get configuration for model serialization
        
        Returns:
            Dictionary containing model configuration
        """
        config = super().get_config()
        config.update({
            'n_classes': self.dense.units,
            'n_channels': self.input_shape_[1],
            'n_samples': self.input_shape_[2],
            'dropout_rate': self.dropout1.rate,
            'kernel_length': self.conv1.kernel_size[1],
            'F1': self.conv1.filters,
            'D': self.depthwise.depth_multiplier,
            'F2': self.sep_conv1.filters
        })
        return config
        
    def build_graph(self, input_shape: Tuple[int, int, int, int] = None) -> tf.keras.Model:
        """
        Build model with specified input shape
        
        Args:
            input_shape: Input shape as (batch_size, n_channels, n_samples, 1)
            
        Returns:
            A Keras Model instance
        """
        if input_shape is None:
            input_shape = self.input_shape_ 
            
        x = tf.keras.Input(shape=input_shape[1:], name='input_layer')
        return Model(inputs=[x], outputs=self.call(x))
