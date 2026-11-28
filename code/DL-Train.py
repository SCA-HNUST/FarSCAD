import os
import tensorflow as tf
import numpy as np
from tensorflow.keras import layers, models, Input
from tensorflow.keras import layers, Input
from tensorflow.keras.layers import Input, Lambda
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.layers import Input, Dense, Dropout, BatchNormalization, GlobalAveragePooling1D
from tensorflow.keras.layers import Layer, Input, Dense, Dropout, LayerNormalization, MultiHeadAttention
from tensorflow.keras.losses import CategoricalCrossentropy
from tensorflow.keras.optimizers import Adam, RMSprop
from tensorflow.keras.layers import Lambda
from tensorflow.keras.utils import to_categorical
from keras.layers import Flatten, Input, Conv1D, AveragePooling1D, UpSampling1D, Reshape
import matplotlib.pyplot as plt
from transformer_layers import TransformerEncoder, PositionalEncoding

AES_Sbox = np.array([
    0x63, 0x7C, 0x77, 0x7B, 0xF2, 0x6B, 0x6F, 0xC5, 0x30, 0x01, 0x67, 0x2B, 0xFE, 0xD7, 0xAB, 0x76,
    0xCA, 0x82, 0xC9, 0x7D, 0xFA, 0x59, 0x47, 0xF0, 0xAD, 0xD4, 0xA2, 0xAF, 0x9C, 0xA4, 0x72, 0xC0,
    0xB7, 0xFD, 0x93, 0x26, 0x36, 0x3F, 0xF7, 0xCC, 0x34, 0xA5, 0xE5, 0xF1, 0x71, 0xD8, 0x31, 0x15,
    0x04, 0xC7, 0x23, 0xC3, 0x18, 0x96, 0x05, 0x9A, 0x07, 0x12, 0x80, 0xE2, 0xEB, 0x27, 0xB2, 0x75,
    0x09, 0x83, 0x2C, 0x1A, 0x1B, 0x6E, 0x5A, 0xA0, 0x52, 0x3B, 0xD6, 0xB3, 0x29, 0xE3, 0x2F, 0x84,
    0x53, 0xD1, 0x00, 0xED, 0x20, 0xFC, 0xB1, 0x5B, 0x6A, 0xCB, 0xBE, 0x39, 0x4A, 0x4C, 0x58, 0xCF,
    0xD0, 0xEF, 0xAA, 0xFB, 0x43, 0x4D, 0x33, 0x85, 0x45, 0xF9, 0x02, 0x7F, 0x50, 0x3C, 0x9F, 0xA8,
    0x51, 0xA3, 0x40, 0x8F, 0x92, 0x9D, 0x38, 0xF5, 0xBC, 0xB6, 0xDA, 0x21, 0x10, 0xFF, 0xF3, 0xD2,
    0xCD, 0x0C, 0x13, 0xEC, 0x5F, 0x97, 0x44, 0x17, 0xC4, 0xA7, 0x7E, 0x3D, 0x64, 0x5D, 0x19, 0x73,
    0x60, 0x81, 0x4F, 0xDC, 0x22, 0x2A, 0x90, 0x88, 0x46, 0xEE, 0xB8, 0x14, 0xDE, 0x5E, 0x0B, 0xDB,
    0xE0, 0x32, 0x3A, 0x0A, 0x49, 0x06, 0x24, 0x5C, 0xC2, 0xD3, 0xAC, 0x62, 0x91, 0x95, 0xE4, 0x79,
    0xE7, 0xC8, 0x37, 0x6D, 0x8D, 0xD5, 0x4E, 0xA9, 0x6C, 0x56, 0xF4, 0xEA, 0x65, 0x7A, 0xAE, 0x08,
    0xBA, 0x78, 0x25, 0x2E, 0x1C, 0xA6, 0xB4, 0xC6, 0xE8, 0xDD, 0x74, 0x1F, 0x4B, 0xBD, 0x8B, 0x8A,
    0x70, 0x3E, 0xB5, 0x66, 0x48, 0x03, 0xF6, 0x0E, 0x61, 0x35, 0x57, 0xB9, 0x86, 0xC1, 0x1D, 0x9E,
    0xE1, 0xF8, 0x98, 0x11, 0x69, 0xD9, 0x8E, 0x94, 0x9B, 0x1E, 0x87, 0xE9, 0xCE, 0x55, 0x28, 0xDF,
    0x8C, 0xA1, 0x89, 0x0D, 0xBF, 0xE6, 0x42, 0x68, 0x41, 0x99, 0x2D, 0x0F, 0xB0, 0x54, 0xBB, 0x16
])

AES_InvSbox = np.array([
    0x52, 0x09, 0x6A, 0xD5, 0x30, 0x36, 0xA5, 0x38, 0xBF, 0x40, 0xA3, 0x9E, 0x81, 0xF3, 0xD7, 0xFB,
    0x7C, 0xE3, 0x39, 0x82, 0x9B, 0x2F, 0xFF, 0x87, 0x34, 0x8E, 0x43, 0x44, 0xC4, 0xDE, 0xE9, 0xCB,
    0x54, 0x7B, 0x94, 0x32, 0xA6, 0xC2, 0x23, 0x3D, 0xEE, 0x4C, 0x95, 0x0B, 0x42, 0xFA, 0xC3, 0x4E,
    0x08, 0x2E, 0xA1, 0x66, 0x28, 0xD9, 0x24, 0xB2, 0x76, 0x5B, 0xA2, 0x49, 0x6D, 0x8B, 0xD1, 0x25,
    0x72, 0xF8, 0xF6, 0x64, 0x86, 0x68, 0x98, 0x16, 0xD4, 0xA4, 0x5C, 0xCC, 0x5D, 0x65, 0xB6, 0x92,
    0x6C, 0x70, 0x48, 0x50, 0xFD, 0xED, 0xB9, 0xDA, 0x5E, 0x15, 0x46, 0x57, 0xA7, 0x8D, 0x9D, 0x84,
    0x90, 0xD8, 0xAB, 0x00, 0x8C, 0xBC, 0xD3, 0x0A, 0xF7, 0xE4, 0x58, 0x05, 0xB8, 0xB3, 0x45, 0x06,
    0xD0, 0x2C, 0x1E, 0x8F, 0xCA, 0x3F, 0x0F, 0x02, 0xC1, 0xAF, 0xBD, 0x03, 0x01, 0x13, 0x8A, 0x6B,
    0x3A, 0x91, 0x11, 0x41, 0x4F, 0x67, 0xDC, 0xEA, 0x97, 0xF2, 0xCF, 0xCE, 0xF0, 0xB4, 0xE6, 0x73,
    0x96, 0xAC, 0x74, 0x22, 0xE7, 0xAD, 0x35, 0x85, 0xE2, 0xF9, 0x37, 0xE8, 0x1C, 0x75, 0xDF, 0x6E,
    0x47, 0xF1, 0x1A, 0x71, 0x1D, 0x29, 0xC5, 0x89, 0x6F, 0xB7, 0x62, 0x0E, 0xAA, 0x18, 0xBE, 0x1B,
    0xFC, 0x56, 0x3E, 0x4B, 0xC6, 0xD2, 0x79, 0x20, 0x9A, 0xDB, 0xC0, 0xFE, 0x78, 0xCD, 0x5A, 0xF4,
    0x1F, 0xDD, 0xA8, 0x33, 0x88, 0x07, 0xC7, 0x31, 0xB1, 0x12, 0x10, 0x59, 0x27, 0x80, 0xEC, 0x5F,
    0x60, 0x51, 0x7F, 0xA9, 0x19, 0xB5, 0x4A, 0x0D, 0x2D, 0xE5, 0x7A, 0x9F, 0x93, 0xC9, 0x9C, 0xEF,
    0xA0, 0xE0, 0x3B, 0x4D, 0xAE, 0x2A, 0xF5, 0xB0, 0xC8, 0xEB, 0xBB, 0x3C, 0x83, 0x53, 0x99, 0x61,
    0x17, 0x2B, 0x04, 0x7E, 0xBA, 0x77, 0xD6, 0x26, 0xE1, 0x69, 0x14, 0x63, 0x55, 0x21, 0x0C, 0x7D
])

SM4_Sbox = np.array([
            0xd6, 0x90, 0xe9, 0xfe, 0xcc, 0xe1, 0x3d, 0xb7, 0x16, 0xb6, 0x14, 0xc2, 0x28, 0xfb, 0x2c, 0x05,
            0x2b, 0x67, 0x9a, 0x76, 0x2a, 0xbe, 0x04, 0xc3, 0xaa, 0x44, 0x13, 0x26, 0x49, 0x86, 0x06, 0x99,
            0x9c, 0x42, 0x50, 0xf4, 0x91, 0xef, 0x98, 0x7a, 0x33, 0x54, 0x0b, 0x43, 0xed, 0xcf, 0xac, 0x62,
            0xe4, 0xb3, 0x1c, 0xa9, 0xc9, 0x08, 0xe8, 0x95, 0x80, 0xdf, 0x94, 0xfa, 0x75, 0x8f, 0x3f, 0xa6,
            0x47, 0x07, 0xa7, 0xfc, 0xf3, 0x73, 0x17, 0xba, 0x83, 0x59, 0x3c, 0x19, 0xe6, 0x85, 0x4f, 0xa8,
            0x68, 0x6b, 0x81, 0xb2, 0x71, 0x64, 0xda, 0x8b, 0xf8, 0xeb, 0x0f, 0x4b, 0x70, 0x56, 0x9d, 0x35,
            0x1e, 0x24, 0x0e, 0x5e, 0x63, 0x58, 0xd1, 0xa2, 0x25, 0x22, 0x7c, 0x3b, 0x01, 0x21, 0x78, 0x87,
            0xd4, 0x00, 0x46, 0x57, 0x9f, 0xd3, 0x27, 0x52, 0x4c, 0x36, 0x02, 0xe7, 0xa0, 0xc4, 0xc8, 0x9e,
            0xea, 0xbf, 0x8a, 0xd2, 0x40, 0xc7, 0x38, 0xb5, 0xa3, 0xf7, 0xf2, 0xce, 0xf9, 0x61, 0x15, 0xa1,
            0xe0, 0xae, 0x5d, 0xa4, 0x9b, 0x34, 0x1a, 0x55, 0xad, 0x93, 0x32, 0x30, 0xf5, 0x8c, 0xb1, 0xe3,
            0x1d, 0xf6, 0xe2, 0x2e, 0x82, 0x66, 0xca, 0x60, 0xc0, 0x29, 0x23, 0xab, 0x0d, 0x53, 0x4e, 0x6f,
            0xd5, 0xdb, 0x37, 0x45, 0xde, 0xfd, 0x8e, 0x2f, 0x03, 0xff, 0x6a, 0x72, 0x6d, 0x6c, 0x5b, 0x51,
            0x8d, 0x1b, 0xaf, 0x92, 0xbb, 0xdd, 0xbc, 0x7f, 0x11, 0xd9, 0x5c, 0x41, 0x1f, 0x10, 0x5a, 0xd8,
            0x0a, 0xc1, 0x31, 0x88, 0xa5, 0xcd, 0x7b, 0xbd, 0x2d, 0x74, 0xd0, 0x12, 0xb8, 0xe5, 0xb4, 0xb0,
            0x89, 0x69, 0x97, 0x4a, 0x0c, 0x96, 0x77, 0x7e, 0x65, 0xb9, 0xf1, 0x09, 0xc5, 0x6e, 0xc6, 0x84,
            0x18, 0xf0, 0x7d, 0xec, 0x3a, 0xdc, 0x4d, 0x20, 0x79, 0xee, 0x5f, 0x3e, 0xd7, 0xcb, 0x39, 0x48])

FK = np.array([0xa3b1bac6, 0x56aa3350, 0x677d9197, 0xb27022dc])

CK = np.array([
            0x00070e15,0x1c232a31,0x383f464d,0x545b6269,
            0x70777e85,0x8c939aa1,0xa8afb6bd,0xc4cbd2d9,
            0xe0e7eef5,0xfc030a11,0x181f262d,0x343b4249,
            0x50575e65,0x6c737a81,0x888f969d,0xa4abb2b9,
            0xc0c7ced5,0xdce3eaf1,0xf8ff060d,0x141b2229,
            0x30373e45,0x4c535a61,0x686f767d,0x848b9299,
            0xa0a7aeb5,0xbcc3cad1,0xd8dfe6ed,0xf4fb0209,
            0x10171e25,0x2c333a41,0x484f565d,0x646b7279])


def plot_training_history(history):
    # Extract all metric names from history
    metrics = list(history.history.keys())
    
    # Separate metrics into loss and accuracy categories
    loss_metrics = [m for m in metrics if 'loss' in m and not m.startswith('val_')]
    accuracy_metrics = [m for m in metrics if ('accuracy' in m or 'acc' in m) and not m.startswith('val_')]
    
    # Plot each loss metric in a separate figure
    for metric in loss_metrics:
        plt.figure(figsize=(3, 2))
        plt.plot(history.history[metric], label=metric)
        
        # Plot corresponding validation metric if exists
        val_metric = 'val_' + metric
        if val_metric in history.history:
            plt.plot(history.history[val_metric], label=val_metric)
        
        plt.title(f'{metric.capitalize().replace("_", " ")} Over Epochs')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()
    
    # Plot each accuracy metric in a separate figure
    for metric in accuracy_metrics:
        plt.figure(figsize=(3, 2))
        plt.plot(history.history[metric], label=metric)
        
        # Plot corresponding validation metric if exists
        val_metric = 'val_' + metric
        if val_metric in history.history:
            plt.plot(history.history[val_metric], label=val_metric)
        
        plt.title(f'{metric.capitalize().replace("_", " ")} Over Epochs')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()
		
#============================================================
#CNN Model @ KTH Thesis 2023
#============================================================

def build_cnn_kth(classes=256):
    model = Sequential(name="CNN_KTH-Thesis")
    model.add(Conv1D(input_shape=(20, 1), filters=4, kernel_size=3,
                     activation="relu", padding="same"))
    model.add(AveragePooling1D(pool_size=2, strides=1))
    model.add(Conv1D(filters=8, kernel_size=3,
                     activation="relu", padding="same"))
    model.add(AveragePooling1D(pool_size=2, strides=1))
    model.add(Flatten())
    model.add(Dropout(0.2))
    model.add(Dense(512, activation="relu"))
    model.add(Dense(256, activation="relu"))
    model.add(Dense(classes, activation="softmax", name="predictions"))
    return model
	
def build_cnn_ashes(classes=256):  
    model = Sequential(name="CNN_110_with_dropout")
    model.add(Conv1D(input_shape=(110, 1), filters=4, kernel_size=2, 
                     activation='relu', padding='same', name='conv1'))
    model.add(AveragePooling1D(pool_size=2, strides=1, name='avg_pool1'))
    model.add(Conv1D(filters=8, kernel_size=2, activation='relu', 
                     padding='same', name='conv2'))
    model.add(AveragePooling1D(pool_size=2, strides=1, name='avg_pool2'))
    model.add(Conv1D(filters=16, kernel_size=2, activation='relu', 
                     padding='same', name='conv3'))
    model.add(AveragePooling1D(pool_size=2, strides=1, name='avg_pool3'))
    model.add(Conv1D(filters=32, kernel_size=2, activation='relu', 
                     padding='same', name='conv4'))
    model.add(AveragePooling1D(pool_size=2, strides=1, name='avg_pool4'))
    model.add(Flatten(name='flatten1'))
    model.add(Dropout(0.2, name='dropout1'))
    model.add(Dense(200, activation='relu', name='dense1'))
    model.add(Dense(200, activation='relu', name='dense2'))
    model.add(Dense(classes, activation='softmax', name='output'))
    
    return model
	
def build_mlp_cpss(classes=256):  
    model = Sequential()
    model.add(Dense(200, input_dim=110, activation='relu'))  #input_dim=5  all are 100 nodes before
    model.add(Dense(200, activation='relu'))
    model.add(Dense(300, activation='relu'))	
    model.add(Dense(400, activation='relu'))
    model.add(Dense(classes, activation='softmax'))	
	
    return model

#============================================================
#Simplified Version of Switch-T Transformer Model @ JISA2025
#============================================================

def build_switcht_jisa(classes=256):
    model = Sequential()
    model.add(Input(shape=(20, 1)))
    model.add(Dense(128))
    model.add(PositionalEncoding())
    model.add(BatchNormalization())
    model.add(TransformerEncoder(
        embed_dim=128,
        num_heads=32,
        ff_dim=2048,
        dropout=0.1
    ))
    model.add(LayerNormalization())
    model.add(GlobalAveragePooling1D())
    model.add(Dense(classes, activation="softmax"))
    return model
	
def load_AES_traces(T_path,C_path,K_path):    

    traces = np.load(T_path)
    ct_name = np.load(C_path)      
    key_name = np.load(K_path)  
    key = key_name.astype(int)
    ct = ct_name.astype(int)

    
    labels=np.bitwise_xor(ct,key)
    #indices = np.arange(label.shape[0]) 
    #np.random.shuffle(indices)
    #label = label[indices]
    #traces = traces[indices, :]
    
    return traces, labels

def load_SM4_traces(T_path,C_path,K_path):    

    traces = np.load(T_path)
    ct_name = np.load(C_path)      
    key_name = np.load(K_path)  
    key = key_name.astype(int)
    ct = ct_name.astype(int)

    rk_bytes = key[31]
    C0 = ct[:,0:4]
    C1 = ct[:,4:8]
    C2 = ct[:,8:12]
    C3 = ct[:,12:16]
    tmp = C3 ^ C2 ^ C1 ^ rk_bytes
    sout = SM4_Sbox[tmp]
    
    labels= sout
    indices = np.arange(labels.shape[0]) 
    
    #np.random.shuffle(indices)
    labels = labels[indices, :]
    traces = traces[indices, :]
    
    return traces, labels

def preprocess_batch_traces(traces, source_index):
    """Normalize each full trace, then center within each acquisition batch."""
    traces = np.array(traces, dtype=np.float32, copy=True)
    source_index = np.asarray(source_index)
    if traces.ndim != 2:
        raise ValueError("traces must have shape (n_traces, n_samples)")
    if source_index.ndim != 2 or source_index.shape[1] != 2:
        raise ValueError("source_index must have shape (n_traces, 2)")
    if len(traces) != len(source_index):
        raise ValueError("traces and source_index must have the same number of rows")

    trace_min = traces.min(axis=1, keepdims=True)
    trace_range = traces.max(axis=1, keepdims=True) - trace_min
    traces -= trace_min
    np.divide(traces, trace_range, out=traces, where=trace_range > 0)

    batch_ids = source_index[:, 0]
    for batch_id in np.unique(batch_ids):
        mask = batch_ids == batch_id
        batch_traces = traces[mask]
        batch_mean = batch_traces.mean(axis=0, keepdims=True, dtype=np.float64)
        traces[mask] = batch_traces - batch_mean

    return traces


def load_Kyber_traces(T_path,C_path,K_path):    

    traces = np.load(T_path)
    #message_name = np.load(C_path)      
    message = np.load(K_path)  

    labels= message
    #indices = np.arange(labels.shape[0]) 
    #np.random.shuffle(indices)
    #labels = labels[indices, :]
    #traces = traces[indices, :]
    
    return traces, labels
	
def main_aes():
    # Update the dataset paths below to match your local AES training data.
    learning_rate = 0.00004
    epochs = 50
    target_byte = 0
    T_path = "D:\\FarSCAD\\FarSCAD_aes\\desync_0\\train\\D1\\100_traces_maxmin.npy"
    C_path = "D:\\FarSCAD\\FarSCAD_aes\\desync_0\\train\\D1\\ct.npy"
    K_path = "D:\\FarSCAD\\FarSCAD_aes\\desync_0\\train\\D1\\rk.npy"

    x_train, y_train = load_AES_traces(T_path, C_path, K_path)
    x_train = x_train[:, 190:210]
    x_train = x_train[..., np.newaxis]
    y_train = y_train[:, target_byte]
    model = build_switcht_jisa(classes=256)
    model.compile(optimizer=Adam(learning_rate), loss=CategoricalCrossentropy(), metrics='accuracy')
    print(model.summary())
    history = model.fit(x=x_train, y=to_categorical(y_train, num_classes=256), validation_split=0.2, batch_size=256, epochs=epochs)
    plot_training_history(history)

    model_path = 'D:\\FarSCAD\\aes\\model\\Switch-T_jisa_Byte0_190-210.h5'
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    model.save(model_path)


def main_sm4():
    # Build & Compile for SM4

    learning_rate = 0.00004
    epochs=50
    target_byte = 0
    T_path="D:\\FarSCAD\\FarSCAD_sm4\\desync_0\\train\\D6\\100_traces.npy"
    C_path="D:\\FarSCAD\\FarSCAD_sm4\\desync_0\\train\\D6\\ct.npy"
    K_path="D:\\FarSCAD\\FarSCAD_sm4\\desync_0\\train\\D6\\rk.npy"

    x_train, y_train = load_SM4_traces(T_path,C_path,K_path)
    source_index = np.load(os.path.join(os.path.dirname(T_path), 'source_index.npy'))
    x_train = preprocess_batch_traces(x_train, source_index)
    #plt.plot(x_train[1])
    x_train = x_train[:, 105:125]
    x_train = x_train[..., np.newaxis]
    y_train = y_train[:, target_byte]
    model = build_switcht_jisa(classes=256)
    model.compile(optimizer=Adam(learning_rate), loss=CategoricalCrossentropy(), metrics='accuracy')
    print(model.summary())
    history = model.fit(x=x_train, y=to_categorical(y_train, num_classes=256), validation_split=0.2, batch_size=256, epochs=epochs)
    plot_training_history(history)

    model_path = 'D:\\FarSCAD\\sm4\\model\\Switch-T_jisa_Byte0_105-125.h5'
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    model.save(model_path)


def main_kyber():
    # Build & Compile for Kyber

    learning_rate = 0.00005
    epochs=400
    target_byte = 0
    target_bit = 0
    T_path="D:\\FarSCAD\\FarSCAD_kyber\\desync_0\\train\\D6\\100_traces_maxmin.npy"
    C_path="D:\\FarSCAD\\FarSCAD_kyber\\desync_0\\train\\D6\\100_message.npy"
    K_path="D:\\FarSCAD\\FarSCAD_kyber\\desync_0\\train\\D6\\100_message.npy"

    x_train, y_train = load_Kyber_traces(T_path,C_path,K_path)
    x_train = x_train[:, 50:160]
    y_train = y_train[:, target_byte]
    y_train = y_train & 1
    model = build_mlp_cpss(classes=2)
    model.compile(optimizer=Adam(learning_rate), loss=CategoricalCrossentropy(), metrics='accuracy')
    print(model.summary())
    history = model.fit(x=x_train, y=to_categorical(y_train, num_classes=2), validation_split=0.2, batch_size=256, epochs=epochs)
    plot_training_history(history)

    model_path = 'D:\\FarSCAD\\kyber\\model\\MLP_cpss21_Bit0_50-160.h5'
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    model.save(model_path)


if __name__ == "__main__":
    # Keep exactly one call enabled; comment out the other two.
    main_aes()
   #  main_sm4()
    # main_kyber()
