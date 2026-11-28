import os
import json
import math
import random
import time

import numpy as np

# CUDA paths must be configured before the first TensorFlow import.
CUDA_ROOT = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.2"
if os.path.isdir(CUDA_ROOT):
    os.environ["CUDA_PATH"] = CUDA_ROOT
    os.environ["PATH"] = (
        os.path.join(CUDA_ROOT, "bin") + os.pathsep + os.environ.get("PATH", "")
    )

import tensorflow as tf
from tqdm import tqdm


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# "AES", "SM4", or "KYBER".
dataset = "KYBER"

DATASET_CONFIGS = {
    "AES": {
        "trace_start": 190,
        "trace_len": 20,
        "num_classes": 256,
        "byte_idx": 0,
        "trace_file": r"D:\FarSCAD\FarSCAD_aes\desync_0\train\D1\100_traces_maxmin.npy",
        "ct_file": r"D:\FarSCAD\FarSCAD_aes\desync_0\train\D1\ct.npy",
        "key_file": r"D:\FarSCAD\FarSCAD_aes\desync_0\train\D1\rk.npy",
        "model_tag": "aes_data",
    },
    "SM4": {
        "trace_start": 105,
        "trace_len": 20,
        "num_classes": 256,
        "byte_idx": 0,
        "round_idx": 31,
        "trace_file": r"D:\FarSCAD\FarSCAD_sm4\desync_0\train\D6\100_traces.npy",
        "ct_file": r"D:\FarSCAD\FarSCAD_sm4\desync_0\train\D6\ct.npy",
        "rk_file": r"D:\FarSCAD\FarSCAD_sm4\desync_0\train\D6\rk.npy",
        "source_index_file": r"D:\FarSCAD\FarSCAD_sm4\desync_0\train\D6\source_index.npy",
        "model_tag": "sm4_new2",
    },
    "KYBER": {
        "trace_start": 60,
        "trace_len": 20,
        "num_classes": 2,
        "target_byte": 0,
        "target_bit": 0,
        "trace_file": r"D:\FarSCAD\FarSCAD_kyber\desync_0\train\D6\100_traces_maxmin.npy",
        "message_file": r"D:\FarSCAD\FarSCAD_kyber\desync_0\train\D6\100_message.npy",
        "model_tag": "kyber_bit0_lsb",
    },
}

DATASET = dataset.strip().upper()
if DATASET not in DATASET_CONFIGS:
    raise ValueError(f"Unsupported DATASET={DATASET!r}. Choose AES, SM4, or KYBER.")

DATASET_CONFIG = DATASET_CONFIGS[DATASET]
TRACE_START = DATASET_CONFIG["trace_start"]
TRACE_LEN = DATASET_CONFIG["trace_len"]
NUM_CLASSES = DATASET_CONFIG["num_classes"]

EPOCHS_PRETRAIN = 100
EPOCHS_FINETUNE = 100


BATCH_SIZE_PRETRAIN = 100
BATCH_SIZE_FINETUNE = 200

PROJECTION_DIM = 128
SEED = 42
PROGRESS_UPDATE_INTERVAL = 50
DROP_REMAINDER_TRAIN = True

MODEL_PREFIX = f"tf_cl_{DATASET_CONFIG['model_tag']}"
LAST_MODEL_PATH = os.path.join(BASE_DIR, f"{MODEL_PREFIX}_last.h5")
BEST_ACC_MODEL_PATH = os.path.join(BASE_DIR, f"{MODEL_PREFIX}_best_acc.h5")
BEST_LOSS_MODEL_PATH = os.path.join(BASE_DIR, f"{MODEL_PREFIX}_best_loss.h5")

# SM4 S-box used to generate labels directly from ciphertexts and round keys.
SM4_SBOX = np.array(
    [
        0xD6, 0x90, 0xE9, 0xFE, 0xCC, 0xE1, 0x3D, 0xB7,
        0x16, 0xB6, 0x14, 0xC2, 0x28, 0xFB, 0x2C, 0x05,
        0x2B, 0x67, 0x9A, 0x76, 0x2A, 0xBE, 0x04, 0xC3,
        0xAA, 0x44, 0x13, 0x26, 0x49, 0x86, 0x06, 0x99,
        0x9C, 0x42, 0x50, 0xF4, 0x91, 0xEF, 0x98, 0x7A,
        0x33, 0x54, 0x0B, 0x43, 0xED, 0xCF, 0xAC, 0x62,
        0xE4, 0xB3, 0x1C, 0xA9, 0xC9, 0x08, 0xE8, 0x95,
        0x80, 0xDF, 0x94, 0xFA, 0x75, 0x8F, 0x3F, 0xA6,
        0x47, 0x07, 0xA7, 0xFC, 0xF3, 0x73, 0x17, 0xBA,
        0x83, 0x59, 0x3C, 0x19, 0xE6, 0x85, 0x4F, 0xA8,
        0x68, 0x6B, 0x81, 0xB2, 0x71, 0x64, 0xDA, 0x8B,
        0xF8, 0xEB, 0x0F, 0x4B, 0x70, 0x56, 0x9D, 0x35,
        0x1E, 0x24, 0x0E, 0x5E, 0x63, 0x58, 0xD1, 0xA2,
        0x25, 0x22, 0x7C, 0x3B, 0x01, 0x21, 0x78, 0x87,
        0xD4, 0x00, 0x46, 0x57, 0x9F, 0xD3, 0x27, 0x52,
        0x4C, 0x36, 0x02, 0xE7, 0xA0, 0xC4, 0xC8, 0x9E,
        0xEA, 0xBF, 0x8A, 0xD2, 0x40, 0xC7, 0x38, 0xB5,
        0xA3, 0xF7, 0xF2, 0xCE, 0xF9, 0x61, 0x15, 0xA1,
        0xE0, 0xAE, 0x5D, 0xA4, 0x9B, 0x34, 0x1A, 0x55,
        0xAD, 0x93, 0x32, 0x30, 0xF5, 0x8C, 0xB1, 0xE3,
        0x1D, 0xF6, 0xE2, 0x2E, 0x82, 0x66, 0xCA, 0x60,
        0xC0, 0x29, 0x23, 0xAB, 0x0D, 0x53, 0x4E, 0x6F,
        0xD5, 0xDB, 0x37, 0x45, 0xDE, 0xFD, 0x8E, 0x2F,
        0x03, 0xFF, 0x6A, 0x72, 0x6D, 0x6C, 0x5B, 0x51,
        0x8D, 0x1B, 0xAF, 0x92, 0xBB, 0xDD, 0xBC, 0x7F,
        0x11, 0xD9, 0x5C, 0x41, 0x1F, 0x10, 0x5A, 0xD8,
        0x0A, 0xC1, 0x31, 0x88, 0xA5, 0xCD, 0x7B, 0xBD,
        0x2D, 0x74, 0xD0, 0x12, 0xB8, 0xE5, 0xB4, 0xB0,
        0x89, 0x69, 0x97, 0x4A, 0x0C, 0x96, 0x77, 0x7E,
        0x65, 0xB9, 0xF1, 0x09, 0xC5, 0x6E, 0xC6, 0x84,
        0x18, 0xF0, 0x7D, 0xEC, 0x3A, 0xDC, 0x4D, 0x20,
        0x79, 0xEE, 0x5F, 0x3E, 0xD7, 0xCB, 0x39, 0x48,
    ],
    dtype=np.uint8,
)


def set_seed(seed=42):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def configure_gpu():
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass
    return gpus


set_seed(SEED)


def slice_trace_window(full_traces, trace_start, trace_len):
    if full_traces.ndim != 2:
        raise ValueError(f"Expected traces [N, L], got {full_traces.shape}.")

    trace_end = trace_start + trace_len
    if trace_end > full_traces.shape[1]:
        raise ValueError(
            f"Requested trace window [{trace_start}:{trace_end}], "
            f"but full trace length is {full_traces.shape[1]}."
        )

    return full_traces[:, trace_start:trace_end]


def validate_dataset(traces, labels):
    if traces.ndim != 2 or traces.shape[1] != TRACE_LEN:
        raise ValueError(f"Expected traces [N, {TRACE_LEN}], got {traces.shape}.")
    if labels.ndim != 1:
        raise ValueError(f"Expected labels [N], got {labels.shape}.")
    if len(traces) != len(labels):
        raise ValueError("Trace and label counts must match.")
    if labels.min() < 0 or labels.max() >= NUM_CLASSES:
        raise ValueError(f"Labels must be between 0 and {NUM_CLASSES - 1}.")

    print("Dataset:", DATASET)
    print("Trace window:", f"[{TRACE_START}:{TRACE_START + TRACE_LEN}]")
    print("Loaded traces:", traces.shape)
    print("Loaded labels:", labels.shape)
    print("Label range:", int(labels.min()), int(labels.max()))
    return traces.astype(np.float32, copy=False), labels.astype(np.int64, copy=False)


def load_aes_dataset(config):
    full_traces = np.load(config["trace_file"], allow_pickle=False).astype(np.float32)
    ciphertexts = np.load(config["ct_file"], allow_pickle=False).astype(np.uint8)
    round_keys = np.load(config["key_file"], allow_pickle=False).astype(np.uint8)
    byte_idx = config["byte_idx"]

    if ciphertexts.ndim != 2 or ciphertexts.shape[1] <= byte_idx:
        raise ValueError(
            f"Expected ciphertexts [N, >= {byte_idx + 1}], " f"got {ciphertexts.shape}."
        )
    if round_keys.ndim != 2 or round_keys.shape[1] <= byte_idx:
        raise ValueError(
            f"Expected round keys [N, >= {byte_idx + 1}], " f"got {round_keys.shape}."
        )
    if not (len(full_traces) == len(ciphertexts) == len(round_keys)):
        raise ValueError("Trace, ciphertext, and round-key counts must match.")

    traces = slice_trace_window(full_traces, config["trace_start"], config["trace_len"])
    labels = np.bitwise_xor(ciphertexts[:, byte_idx], round_keys[:, byte_idx])
    print(f"AES label: ct[:, {byte_idx}] XOR rk[:, {byte_idx}]")
    return validate_dataset(traces, labels)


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


def load_sm4_dataset(config):
    full_traces = np.load(config["trace_file"], allow_pickle=False).astype(np.float32)
    source_index = np.load(config["source_index_file"], allow_pickle=False)
    full_traces = preprocess_batch_traces(full_traces, source_index)
    ciphertexts = np.load(config["ct_file"], allow_pickle=False).astype(np.uint8)
    round_keys = np.load(config["rk_file"], allow_pickle=False).astype(np.uint8)
    byte_idx = config["byte_idx"]
    round_idx = config["round_idx"]

    if ciphertexts.ndim != 2 or ciphertexts.shape[1] < 16:
        raise ValueError(
            f"Expected SM4 ciphertexts [N, >=16], got {ciphertexts.shape}."
        )
    if round_keys.ndim == 3:
        if round_keys.shape[1] <= round_idx or round_keys.shape[2] <= byte_idx:
            raise ValueError(
                f"Cannot read round_keys[:, {round_idx}, {byte_idx}] "
                f"from {round_keys.shape}."
            )
        round_key_bytes = round_keys[:, round_idx, byte_idx]
    elif round_keys.ndim == 2:
        if round_keys.shape[0] <= round_idx or round_keys.shape[1] <= byte_idx:
            raise ValueError(
                f"Cannot read round_keys[{round_idx}, {byte_idx}] "
                f"from {round_keys.shape}."
            )
        round_key_bytes = np.full(
            len(ciphertexts),
            round_keys[round_idx, byte_idx],
            dtype=np.uint8,
        )
    else:
        raise ValueError(
            f"Expected SM4 round keys [N, 32, 4] or [32, 4], "
            f"got {round_keys.shape}."
        )

    if not (len(full_traces) == len(ciphertexts) == len(round_key_bytes)):
        raise ValueError("SM4 trace, ciphertext, and round-key counts must match.")

    traces = slice_trace_window(full_traces, config["trace_start"], config["trace_len"])
    ct_mix = (
        ciphertexts[:, 4 + byte_idx]
        ^ ciphertexts[:, 8 + byte_idx]
        ^ ciphertexts[:, 12 + byte_idx]
    )
    labels = SM4_SBOX[ct_mix ^ round_key_bytes]
    print(
        f"SM4 label: S-box(ct[4+{byte_idx}] XOR ct[8+{byte_idx}] "
        f"XOR ct[12+{byte_idx}] XOR rk[{round_idx}, {byte_idx}])"
    )
    return validate_dataset(traces, labels)


def load_kyber_dataset(config):
    full_traces = np.load(config["trace_file"], allow_pickle=False).astype(np.float32)
    messages = np.load(config["message_file"], allow_pickle=False).astype(np.uint8)
    target_byte = config["target_byte"]
    target_bit = config["target_bit"]

    if messages.ndim != 2 or messages.shape[1] <= target_byte:
        raise ValueError(
            f"Expected messages [N, >= {target_byte + 1}], " f"got {messages.shape}."
        )
    if len(full_traces) != len(messages):
        raise ValueError("Trace and message counts must match.")
    if not 0 <= target_bit <= 7:
        raise ValueError("target_bit must be between 0 and 7.")

    traces = slice_trace_window(full_traces, config["trace_start"], config["trace_len"])
    # LSB-first: target_bit=0 is message[:, target_byte] & 1.
    labels = (messages[:, target_byte] >> target_bit) & 1
    print(f"Kyber label: message byte {target_byte}, " f"bit {target_bit} (LSB-first)")
    return validate_dataset(traces, labels)


def load_selected_dataset():
    loaders = {
        "AES": load_aes_dataset,
        "SM4": load_sm4_dataset,
        "KYBER": load_kyber_dataset,
    }
    return loaders[DATASET](DATASET_CONFIG)


def build_datasets(traces, labels):
    rng = np.random.default_rng(SEED)
    indices = rng.permutation(len(traces))
    train_size = int(0.8 * len(traces))
    train_indices = indices[:train_size]
    val_indices = indices[train_size:]

    if len(train_indices) == 0 or len(val_indices) == 0:
        raise ValueError("Training and validation sets must both be non-empty.")

    train_traces = traces[train_indices]
    train_labels = labels[train_indices]
    val_traces = traces[val_indices]
    val_labels = labels[val_indices]

    pretrain_dataset = (
        tf.data.Dataset.from_tensor_slices((train_traces, train_labels))
        .shuffle(len(train_traces), seed=SEED, reshuffle_each_iteration=True)
        .batch(BATCH_SIZE_PRETRAIN, drop_remainder=DROP_REMAINDER_TRAIN)
        .prefetch(tf.data.AUTOTUNE)
    )

    finetune_dataset = (
        tf.data.Dataset.from_tensor_slices((train_traces, train_labels))
        .shuffle(len(train_traces), seed=SEED, reshuffle_each_iteration=True)
        .batch(BATCH_SIZE_FINETUNE, drop_remainder=DROP_REMAINDER_TRAIN)
        .prefetch(tf.data.AUTOTUNE)
    )

    val_dataset = (
        tf.data.Dataset.from_tensor_slices((val_traces, val_labels))
        .batch(BATCH_SIZE_FINETUNE, drop_remainder=False)
        .prefetch(tf.data.AUTOTUNE)
    )

    if DROP_REMAINDER_TRAIN:
        pretrain_steps = len(train_traces) // BATCH_SIZE_PRETRAIN
        finetune_steps = len(train_traces) // BATCH_SIZE_FINETUNE
        dropped_pretrain = len(train_traces) % BATCH_SIZE_PRETRAIN
        dropped_finetune = len(train_traces) % BATCH_SIZE_FINETUNE
    else:
        pretrain_steps = math.ceil(len(train_traces) / BATCH_SIZE_PRETRAIN)
        finetune_steps = math.ceil(len(train_traces) / BATCH_SIZE_FINETUNE)
        dropped_pretrain = 0
        dropped_finetune = 0

    val_steps = math.ceil(len(val_traces) / BATCH_SIZE_FINETUNE)

    if pretrain_steps == 0 or finetune_steps == 0:
        raise ValueError("Training set is smaller than the configured batch size.")

    if dropped_pretrain or dropped_finetune:
        print(
            "Dropped training samples due to fixed batch shapes: "
            f"pretrain={dropped_pretrain}, finetune={dropped_finetune}"
        )

    return (
        pretrain_dataset,
        finetune_dataset,
        val_dataset,
        len(train_traces),
        len(val_traces),
        pretrain_steps,
        finetune_steps,
        val_steps,
    )


class VectorizedSCAAugmenter:
    def __init__(
        self,
        trace_len=20,
        augmentations=("RS", "RC", "RD"),
        shift_max=1,
        crop_len=2,
        crop_prob=0.5,
        denoise_window_max=3,
    ):
        self.trace_len = trace_len
        self.augmentations = tuple(name.upper() for name in augmentations)
        self.shift_max = shift_max
        self.crop_len = crop_len
        self.crop_prob = crop_prob
        self.denoise_window_max = denoise_window_max

        unknown = set(self.augmentations) - {"RS", "RC", "RD"}
        if unknown:
            raise ValueError(f"Unknown augmentations: {unknown}")
        if not 0.0 <= crop_prob <= 1.0:
            raise ValueError("crop_prob must be between 0 and 1.")
        if not 0 <= crop_len < trace_len:
            raise ValueError("crop_len must satisfy 0 <= crop_len < trace_len.")

    def random_shift(self, x):
        if self.shift_max <= 0:
            return x
        batch_size = tf.shape(x)[0]
        shifts = tf.random.uniform(
            [batch_size],
            minval=-self.shift_max,
            maxval=self.shift_max + 1,
            dtype=tf.int32,
        )
        output_positions = tf.range(self.trace_len, dtype=tf.int32)[None, :]
        source_positions = output_positions - shifts[:, None]
        valid = (source_positions >= 0) & (source_positions < self.trace_len)
        source_positions = tf.clip_by_value(source_positions, 0, self.trace_len - 1)

        shifted = tf.gather(x, source_positions, axis=1, batch_dims=1)
        fill = tf.broadcast_to(
            tf.reduce_mean(x, axis=1, keepdims=True), tf.shape(shifted)
        )
        return tf.where(valid[:, :, None], shifted, fill)

    def random_crop(self, x):
        if self.crop_len <= 0:
            return x

        batch_size = tf.shape(x)[0]
        channels = tf.shape(x)[2]
        apply_crop = tf.random.uniform([batch_size]) < self.crop_prob
        crop_starts = tf.random.uniform(
            [batch_size],
            minval=0,
            maxval=self.trace_len - self.crop_len + 1,
            dtype=tf.int32,
        )
        positions = tf.range(self.trace_len, dtype=tf.int32)[None, :]
        keep = (positions < crop_starts[:, None]) | (
            positions >= crop_starts[:, None] + self.crop_len
        )

        remaining = tf.boolean_mask(x, keep)
        remaining = tf.reshape(
            remaining,
            [batch_size, self.trace_len - self.crop_len, channels],
        )
        resized = tf.image.resize(
            remaining[:, :, None, :],
            size=(self.trace_len, 1),
            method="bilinear",
            antialias=False,
        )[:, :, 0, :]
        return tf.where(apply_crop[:, None, None], resized, x)

    def random_denoising(self, x):
        if self.denoise_window_max <= 1:
            return x

        batch_size = tf.shape(x)[0]
        window_sizes = tf.random.uniform(
            [batch_size],
            minval=1,
            maxval=self.denoise_window_max + 1,
            dtype=tf.int32,
        )
        output = x
        for window_size in range(2, self.denoise_window_max + 1):
            left_padding = (window_size - 1) // 2
            right_padding = window_size // 2

            if left_padding:
                left_values = tf.repeat(x[:, :1, :], repeats=left_padding, axis=1)
            else:
                left_values = x[:, :0, :]

            if right_padding:
                right_values = tf.repeat(x[:, -1:, :], repeats=right_padding, axis=1)
            else:
                right_values = x[:, :0, :]

            padded = tf.concat([left_values, x, right_values], axis=1)
            denoised = tf.nn.avg_pool1d(
                padded,
                ksize=window_size,
                strides=1,
                padding="VALID",
                data_format="NWC",
            )

            output = tf.where(
                (window_sizes == window_size)[:, None, None],
                denoised,
                output,
            )

        return output

    def __call__(self, inputs):
        x = tf.convert_to_tensor(inputs, dtype=tf.float32)
        if x.shape.rank == 2:
            x = x[:, :, None]
        if x.shape.rank != 3:
            raise ValueError(f"Expected [B, L] or [B, L, C], got {x.shape}.")

        augmented = x
        for name in self.augmentations:
            if name == "RS":
                augmented = self.random_shift(augmented)
            elif name == "RC":
                augmented = self.random_crop(augmented)
            elif name == "RD":
                augmented = self.random_denoising(augmented)
        return augmented


class CLShortTraceCNN(tf.keras.Model):
    def __init__(self, trace_len=20, num_classes=256, projection_dim=128):
        super().__init__()
        if trace_len < 4:
            raise ValueError("trace_len must be at least 4.")

        self.encoder = tf.keras.Sequential(
            [
                tf.keras.layers.Conv1D(
                    64,
                    3,
                    padding="same",
                    activation="relu",
                    kernel_initializer="glorot_uniform",
                    bias_initializer="zeros",
                ),
                tf.keras.layers.AveragePooling1D(pool_size=2, strides=2),
                tf.keras.layers.Conv1D(
                    128,
                    3,
                    padding="same",
                    activation="relu",
                    kernel_initializer="glorot_uniform",
                    bias_initializer="zeros",
                ),
                tf.keras.layers.AveragePooling1D(pool_size=2, strides=2),
                tf.keras.layers.Flatten(),
            ],
            name="encoder",
        )

        self.projector = tf.keras.Sequential(
            [
                tf.keras.layers.Dense(
                    256,
                    activation="relu",
                    kernel_initializer="glorot_uniform",
                    bias_initializer="zeros",
                ),
                tf.keras.layers.Dense(
                    projection_dim,
                    kernel_initializer="glorot_uniform",
                    bias_initializer="zeros",
                ),
            ],
            name="projector",
        )

        self.classifier = tf.keras.Sequential(
            [
                tf.keras.layers.Dense(
                    1024,
                    activation="relu",
                    kernel_initializer="glorot_uniform",
                    bias_initializer="zeros",
                ),
                tf.keras.layers.Dense(
                    512,
                    activation="relu",
                    kernel_initializer="glorot_uniform",
                    bias_initializer="zeros",
                ),
                tf.keras.layers.Dense(
                    num_classes,
                    activation="softmax",
                    kernel_initializer="glorot_uniform",
                    bias_initializer="zeros",
                ),
            ],
            name="classifier",
        )

    def call(self, inputs, mode="train_ce", training=False):
        x = tf.convert_to_tensor(inputs, dtype=tf.float32)
        if x.shape.rank == 2:
            x = x[:, :, None]

        features = self.encoder(x, training=training)
        if mode == "pretrain_cl":
            return self.projector(features, training=training)
        if mode == "train_ce":
            return self.classifier(features, training=training)
        if mode == "features":
            return features
        raise ValueError(f"Unknown mode: {mode}")


def nt_xent_loss(z1, z2, temperature=0.07):
    batch_size = tf.shape(z1)[0]
    z1 = tf.math.l2_normalize(tf.cast(z1, tf.float32), axis=1)
    z2 = tf.math.l2_normalize(tf.cast(z2, tf.float32), axis=1)
    features = tf.concat([z1, z2], axis=0)

    logits = tf.matmul(features, features, transpose_b=True) / temperature
    logits = tf.linalg.set_diag(
        logits,
        tf.fill([2 * batch_size], tf.cast(-1e9, logits.dtype)),
    )

    labels = tf.concat(
        [tf.range(batch_size) + batch_size, tf.range(batch_size)], axis=0
    )
    losses = tf.nn.sparse_softmax_cross_entropy_with_logits(
        labels=labels, logits=logits
    )
    return tf.reduce_mean(losses)


def create_pretrain_optimizer():
    return tf.keras.optimizers.Adam(learning_rate=1e-5)


def create_finetune_optimizer():
    return tf.keras.optimizers.RMSprop(
        learning_rate=1e-4,
        rho=0.99,
        momentum=0.0,
        epsilon=1e-8,
        centered=False,
    )


def save_model_state(path, model, epoch, val_loss, val_accuracy):
    trace_input = tf.keras.Input(shape=(TRACE_LEN,), name="trace")
    expanded_trace = tf.keras.layers.Reshape((TRACE_LEN, 1), name="add_channel")(
        trace_input
    )
    features = model.encoder(expanded_trace, training=False)
    probabilities = model.classifier(features, training=False)
    inference_model = tf.keras.Model(
        inputs=trace_input,
        outputs=probabilities,
        name="cl_short_trace_classifier",
    )
    inference_model.compile(
        optimizer=create_finetune_optimizer(),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )
    inference_model.save(path, include_optimizer=True, save_format="h5")

    metadata = {
        "dataset": DATASET,
        "epoch": int(epoch),
        "val_loss": float(val_loss),
        "val_accuracy": float(val_accuracy),
        "trace_start": TRACE_START,
        "trace_len": TRACE_LEN,
        "loss": "sparse_categorical_crossentropy",
        "metric": "accuracy",
        "num_classes": NUM_CLASSES,
        "projection_dim": PROJECTION_DIM,
    }
    with open(os.path.splitext(path)[0] + ".json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)


def pretrain_contrastive(
    model,
    augmenter,
    train_dataset,
    steps_per_epoch,
):
    print("\n========== Optimized Contrastive Pretraining ==========")

    optimizer = create_pretrain_optimizer()
    variables = model.encoder.trainable_variables + model.projector.trainable_variables
    loss_metric = tf.keras.metrics.Mean(name="pretrain_loss")

    @tf.function(reduce_retracing=True)
    def train_step(traces):
        view1 = augmenter(traces)
        view2 = augmenter(traces)

        with tf.GradientTape() as tape:
            combined_views = tf.concat([view1, view2], axis=0)
            combined_projection = model(
                combined_views, mode="pretrain_cl", training=True
            )
            z1, z2 = tf.split(combined_projection, num_or_size_splits=2, axis=0)

            contrastive_loss = nt_xent_loss(z1, z2, temperature=0.07)
            weight_penalty = 1e-4 * tf.add_n(
                [tf.nn.l2_loss(variable) for variable in variables]
            )
            total_loss = contrastive_loss + weight_penalty

        gradients = tape.gradient(total_loss, variables)
        optimizer.apply_gradients(
            [
                (gradient, variable)
                for gradient, variable in zip(gradients, variables)
                if gradient is not None
            ]
        )
        loss_metric.update_state(contrastive_loss)
        return contrastive_loss

    for epoch in range(EPOCHS_PRETRAIN):
        loss_metric.reset_state()
        progress = tqdm(
            train_dataset,
            total=steps_per_epoch,
            desc=f"CL Pretrain {epoch + 1}/{EPOCHS_PRETRAIN}",
        )

        for step, (traces, _) in enumerate(progress, start=1):
            train_step(traces)

            if step % PROGRESS_UPDATE_INTERVAL == 0 or step == steps_per_epoch:
                progress.set_postfix(
                    {"NT-Xent": f"{float(loss_metric.result().numpy()):.4f}"}
                )

        average_loss = float(loss_metric.result().numpy())
        print(f"Epoch {epoch + 1}: average NT-Xent loss={average_loss:.6f}")


def finetune_classifier(
    model,
    train_dataset,
    val_dataset,
    train_steps,
    val_steps,
):
    print("\n========== Optimized Supervised Fine-Tuning ==========")

    optimizer = create_finetune_optimizer()
    criterion = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False)
    variables = model.encoder.trainable_variables + model.classifier.trainable_variables

    train_loss_metric = tf.keras.metrics.Mean(name="train_loss")
    train_accuracy_metric = tf.keras.metrics.SparseCategoricalAccuracy(
        name="train_accuracy"
    )
    val_loss_metric = tf.keras.metrics.Mean(name="val_loss")
    val_accuracy_metric = tf.keras.metrics.SparseCategoricalAccuracy(
        name="val_accuracy"
    )

    @tf.function(reduce_retracing=True)
    def train_step(traces, labels):
        with tf.GradientTape() as tape:
            probabilities = model(traces, mode="train_ce", training=True)
            loss = criterion(labels, probabilities)

        gradients = tape.gradient(loss, variables)
        optimizer.apply_gradients(
            [
                (gradient, variable)
                for gradient, variable in zip(gradients, variables)
                if gradient is not None
            ]
        )
        train_loss_metric.update_state(loss)
        train_accuracy_metric.update_state(labels, probabilities)

    @tf.function(reduce_retracing=True)
    def validation_step(traces, labels):
        probabilities = model(traces, mode="train_ce", training=False)
        loss = criterion(labels, probabilities)
        val_loss_metric.update_state(loss)
        val_accuracy_metric.update_state(labels, probabilities)

    best_val_loss = float("inf")
    best_val_accuracy = -1.0
    best_loss_epoch = 0
    best_accuracy_epoch = 0

    for epoch in range(EPOCHS_FINETUNE):
        current_epoch = epoch + 1
        train_loss_metric.reset_state()
        train_accuracy_metric.reset_state()
        val_loss_metric.reset_state()
        val_accuracy_metric.reset_state()

        progress = tqdm(
            train_dataset,
            total=train_steps,
            desc=f"CE Finetune {current_epoch}/{EPOCHS_FINETUNE}",
        )

        for step, (traces, labels) in enumerate(progress, start=1):
            train_step(traces, labels)

            if step % PROGRESS_UPDATE_INTERVAL == 0 or step == train_steps:
                progress.set_postfix(
                    {
                        "CE": f"{float(train_loss_metric.result().numpy()):.4f}",
                        "Acc": (f"{float(train_accuracy_metric.result().numpy()):.4f}"),
                    }
                )

        validation_progress = tqdm(
            val_dataset,
            total=val_steps,
            desc="Validation",
            leave=False,
        )
        for traces, labels in validation_progress:
            validation_step(traces, labels)

        average_train_loss = float(train_loss_metric.result().numpy())
        average_train_accuracy = float(train_accuracy_metric.result().numpy())
        average_val_loss = float(val_loss_metric.result().numpy())
        average_val_accuracy = float(val_accuracy_metric.result().numpy())

        print(
            f"Epoch {current_epoch}: "
            f"train_loss={average_train_loss:.4f}, "
            f"train_acc={average_train_accuracy:.4f}, "
            f"val_loss={average_val_loss:.4f}, "
            f"val_acc={average_val_accuracy:.4f}"
        )

        if average_val_loss < best_val_loss:
            best_val_loss = average_val_loss
            best_loss_epoch = current_epoch
            save_model_state(
                BEST_LOSS_MODEL_PATH,
                model,
                current_epoch,
                average_val_loss,
                average_val_accuracy,
            )
            print(
                f"[Saved best loss] epoch={current_epoch}, "
                f"loss={average_val_loss:.6f}, acc={average_val_accuracy:.6f}"
            )

        if average_val_accuracy > best_val_accuracy:
            best_val_accuracy = average_val_accuracy
            best_accuracy_epoch = current_epoch
            save_model_state(
                BEST_ACC_MODEL_PATH,
                model,
                current_epoch,
                average_val_loss,
                average_val_accuracy,
            )
            print(
                f"[Saved best accuracy] epoch={current_epoch}, "
                f"loss={average_val_loss:.6f}, acc={average_val_accuracy:.6f}"
            )

        save_model_state(
            LAST_MODEL_PATH,
            model,
            current_epoch,
            average_val_loss,
            average_val_accuracy,
        )

    print("\n========== Fine-Tuning Summary ==========")
    print(f"Best validation loss: {best_val_loss:.6f} at epoch {best_loss_epoch}")
    print(
        f"Best validation accuracy: "
        f"{best_val_accuracy:.6f} at epoch {best_accuracy_epoch}"
    )


def print_model_file_information():
    paths = {
        "Last model": LAST_MODEL_PATH,
        "Best accuracy model": BEST_ACC_MODEL_PATH,
        "Best loss model": BEST_LOSS_MODEL_PATH,
    }

    for name, path in paths.items():
        if not os.path.exists(path):
            print(f"{name}: not found")
            continue

        info_path = os.path.splitext(path)[0] + ".json"
        with open(info_path, "r", encoding="utf-8") as file:
            metadata = json.load(file)

        print(
            f"{name}: {path} ({os.path.getsize(path) / 1024:.2f} KB), "
            f"epoch={metadata['epoch']}, "
            f"val_loss={metadata['val_loss']:.6f}, "
            f"val_acc={metadata['val_accuracy']:.6f}"
        )


def main():
    total_start_time = time.time()
    gpus = configure_gpu()

    print("TensorFlow:", tf.__version__)
    print("GPUs:", gpus)
    print("Selected dataset:", DATASET)
    print("Vectorized augmentation: enabled")
    print("Combined contrastive forward pass: enabled")

    traces, labels = load_selected_dataset()

    (
        pretrain_dataset,
        finetune_dataset,
        val_dataset,
        train_size,
        val_size,
        pretrain_steps,
        finetune_steps,
        val_steps,
    ) = build_datasets(traces, labels)

    print(f"Training samples: {train_size}")
    print(f"Validation samples: {val_size}")
    print(f"Pretrain steps per epoch: {pretrain_steps}")
    print(f"Finetune steps per epoch: {finetune_steps}")

    model = CLShortTraceCNN(TRACE_LEN, NUM_CLASSES, PROJECTION_DIM)
    dummy = tf.zeros((1, TRACE_LEN), dtype=tf.float32)
    model(dummy, mode="train_ce", training=False)
    model(dummy, mode="pretrain_cl", training=False)

    augmenter = VectorizedSCAAugmenter(
        trace_len=TRACE_LEN,
        augmentations=("RS", "RC", "RD"),
        shift_max=1,
        crop_len=2,
        crop_prob=0.5,
        denoise_window_max=3,
    )

    pretrain_contrastive(
        model,
        augmenter,
        pretrain_dataset,
        pretrain_steps,
    )

    finetune_classifier(
        model,
        finetune_dataset,
        val_dataset,
        finetune_steps,
        val_steps,
    )

    print("\n==============================")
    print(f"Parameters: {model.count_params():,}")
    print(f"Training time: {time.time() - total_start_time:.2f} s")
    print("==============================")
    print_model_file_information()


if __name__ == "__main__":
    main()
