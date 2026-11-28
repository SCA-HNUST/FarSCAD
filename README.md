# FarSCAD Website and Code

This repository contains the FarSCAD (Far-field Side-Channel Attack Dataset) website, related experimental code, and pretrained baseline models for AES, SM4, and Kyber.

## Website

The website is built with HTML, CSS, and JavaScript and is hosted using GitHub Pages. Website files remain in the repository root, with assets in `assets/`.

## Preview Locally

Open `index.html` directly, or serve the folder with any static file server.

## Code

The `code/` directory contains the training and testing scripts for the FarSCAD dataset, including AES, SM4, and Kyber.

### Testing: `DL-Test.py`

`DL-Test.py` loads trained models and evaluates them using the corresponding traces and reference data. It provides three entry functions: `main_aes()`, `main_sm4()`, and `main_kyber()`.

* **AES and SM4:** Compute key-byte ranks from accumulated prediction probabilities and report average Partial Guessing Entropy (PGE) over repeated random trace selections.
* **Kyber:** Evaluate binary classification of a selected message bit.

Enable the desired entry function and comment out the other two. Set the data and model paths before running. The trace window is read from the model filename.

### Baseline Training: `DL-Train.py` and `CL-NN_Train.py`

Both scripts train baseline models for AES, SM4, and Kyber. CL-NN is provided separately because its two-stage workflow—contrastive pretraining followed by supervised fine-tuning—is more complex.

|Training architecture|Input samples|Training script|
|-|-:|-|
|`CNN_ashes20`|110|`DL-Train.py`|
|`MLP_cpss21`|110|`DL-Train.py`|
|`Switch-T_jisa25`|20|`DL-Train.py`|
|`CL-NN_tifs25`|20|`CL-NN_Train.py`|

In `DL-Train.py`, select the algorithm entry function and model builder. In `CL-NN_Train.py`, select the algorithm through `dataset` and `DATASET_CONFIGS`. Match the data paths and trace window to the selected model. AES and SM4 use 256 classes for a byte-valued label; Kyber uses two classes for a bit-valued label.

SM4 traces undergo an additional preprocessing step before training and testing.

### Shared Dependency: `transformer_layers.py`

Keep this module alongside `DL-Train.py` and `DL-Test.py`, which import it when building or loading Transformer models. `CL-NN_Train.py` defines its own CNN architecture and does not import this module.

## Pretrained Baseline Models

Pretrained baseline models are provided in three ZIP archives in the repository root, with four model families for each of AES, SM4, and Kyber (12 models in total):

- [Model_AES.zip](Model_AES.zip)
- [Model_SM4.zip](Model_SM4.zip)
- [Model_kyber.zip](Model_kyber.zip)

Download and extract the required archive, then set the model path in `DL-Test.py` to the extracted `.h5` file and configure the corresponding data paths. The pretrained models can be used for testing without retraining.

|AES (`Model_AES.zip`)|SM4 (`Model_SM4.zip`)|Kyber (`Model_kyber.zip`)|
|-|-|-|
|`CL-NN_tifs_Byte0_190-210.h5`|`CL-NN_tifs_Byte0_105-125.h5`|`CL-NN_tifs_Bit0_60-80.h5`|
|`CNN_ashes_Byte0_190-300.h5`|`CNN_ashes_Byte0_25-135.h5`|`CNN_ashes_Bit0_30-140.h5`|
|`MLP_cpss_Byte0_190-300.h5`|`mlp_cpss_Byte0_25-135.h5`|`MLP_cpss_Bit0_30-140.h5`|
|`Switch-T_jisa_Byte0_190-210.h5`|`Switch-T_jisa_Byte0_105-125.h5`|`Switch-T_jisa_Bit0_60-80.h5`|

Model filenames follow this convention:

```text
<Model>_<Publication venue>_<Attack position>_<Trace window>.h5
```

For example, `CNN_ashes_Byte0_190-300.h5` identifies the CNN baseline from ASHES, targeting byte 0 and using the trace window `190:300` (110 samples). Publication names use abbreviations such as `tifs`, `ashes`, `cpss`, and `jisa`. `Byte0` or `Bit0` identifies the attack target, and the window uses an inclusive start and exclusive end. Filenames omit the year suffixes used in the baseline architecture names above.

