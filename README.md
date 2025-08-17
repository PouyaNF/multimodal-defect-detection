# 🏭 Multimodal Neural Network for Manufacturing Defect Detection

![Python](https://img.shields.io/badge/python-3.9+-blue.svg) ![PyTorch](https://img.shields.io/badge/framework-PyTorch-red.svg) ![License](https://img.shields.io/badge/license-MIT-green.svg)

Multimodal Deep Learning system to detect manufacturing defects by combining **visual inspection** (images) with **numeric sensor data** (vibration, temperature, pressure, etc.). Designed for reproducibility, robustness, and easy extension.


---

## Table of Contents

- [Quick Summary](#quick-summary)  
- [Features](#features)  
- [Model Architecture](#model-architecture)  
- [Expected Input Data](#expected-input-data)  
- [Project Structure](#project-structure)  
- [Installation](#installation)  
- [Configuration](#configuration)  
- [Usage](#usage)  
- [Outputs & Logs](#outputs--logs)  
- [Tips & Best Practices](#tips--best-practices)  
- [Extending the Project](#extending-the-project)  
- [License](#license)  
- [Contact](#contact)  

---

## Quick Summary

This repository trains and evaluates a neural network that fuses image features and numeric features for classification. It provides:

- Stratified train/val/test split (no class-leakage)
- Train-only numeric scaling (no leakage)
- Train-derived label encoding (handles string labels)
- Centralized logging and robust error handling
- Early stopping, best-checkpoint saving, class weights, label smoothing, gradient clipping

---

## Features

- **Multimodal fusion** (image CNN + numeric MLP)
- **Stratified splitting** to preserve class distribution
- **Train-only standardization** for numeric features
- **Robust dataset handling** (strict mode or fallback placeholders)
- **Logging**: console + rotating JSON log file
- **Training utilities**: early stopping, checkpointing, class weights
- Easy to swap image encoder for a pretrained backbone

---

## Model Architecture

The model is designed for **multimodal classification** by combining two distinct data streams:

- **Image stream:** Images are processed by a convolutional neural network (CNN) encoder, which extracts a compact feature embedding representing visual characteristics relevant to defect detection.
- **Numeric stream:** Sensor and tabular data (such as vibration, temperature, pressure, etc.) are processed by a multi-layer perceptron (MLP) encoder, which transforms the numeric features into a learned embedding.

### Fusion Strategy: **Late Fusion**

This project uses a **late fusion** approach:
- Each modality (image and numeric) is encoded separately into its own feature vector.
- The two embeddings are **concatenated** after their respective encoders.
- The concatenated vector is then passed through a fusion classifier (another MLP) to produce the final class logits.

**Why late fusion?**
- Late fusion allows each encoder to specialize in its own modality, learning the best representation before combining.
- It is robust to missing or noisy features in one modality.
- It is easy to extend: you can add more modalities (e.g., text) by adding another encoder and concatenating its output.

### Alternative: Early Fusion (Not used here)

In early fusion, raw features from all modalities are concatenated at the input level and processed together. This is less effective for images + tabular data, as their raw representations are very different.

---

## Training Details

### Loss Function

- The model uses **Cross-Entropy Loss** for classification.
- Optionally, **class weights** can be applied to handle class imbalance (enabled via config).
- **Label smoothing** can be enabled to improve generalization and calibration.

### Optimizer

- The default optimizer is **Adam**, which adapts learning rates for each parameter.
- The learning rate and weight decay are configurable in `config.yaml`.

### Other Training Details

- **Early Stopping:** Training stops if validation loss does not improve for a configurable number of epochs (patience).
- **Gradient Clipping:** Optionally clips gradients to prevent exploding gradients.
- **Batch Size:** Configurable; controls the number of samples per training step.
- **Learning Rate Scheduling:** Optionally supported for dynamic learning rate adjustment.
- **Checkpointing:** The best model (by validation loss) is saved, along with periodic checkpoints.
- **Reproducibility:** All random seeds are set for deterministic results.
- **Logging:** Training and validation metrics are logged to both console and file for later analysis.

All these settings can be adjusted in the `config.yaml` file to suit your dataset and hardware.

### Model Components

High-level components:

- **Image encoder (CNN)** → Extracts visual embedding (default 128-D)  
- **Numeric encoder (MLP)** → Encodes sensor/numeric features (default 64-D)  
- **Fusion classifier (MLP)** → Concatenates embeddings → class logits


**Default Architecture Details:**
- **Image Encoder**: 3-layer CNN with BatchNorm, ReLU, MaxPool
- **Numeric Encoder**: 2-layer MLP with ReLU activation
- **Fusion Classifier**: 2-layer MLP with Dropout and ReLU

---

## Expected Input Data

### CSV File Structure
```csv
filename,label,feature1,feature2,feature3,...
image1.jpg,defect,0.5,0.3,0.8,...
image2.jpg,normal,0.2,0.1,0.4,...
...
```

**Required columns:**
- `filename`: Image filename (relative to img_root)
- `label`: Class label (string or numeric)
- Additional columns: Numeric features (vibration, temperature, etc.)

### Image Requirements
- **Format**: RGB images (3 channels)
- **Size**: Configurable (default: 224x224)
- **Location**: Relative to `img_root` path in config

---

## Project Structure

```
Multimodal_NN_System/
├── main.py              # Entry point for training/testing
├── model.py             # Neural network architecture
├── dataset.py           # Data loading and preprocessing
├── trainer.py           # Training loop and utilities
├── evaluator.py         # Model evaluation functions
├── image_transforms.py  # Image augmentation transforms
├── utils.py             # Helper functions and utilities
├── logging_config.py    # Logging configuration
├── config.yaml          # Configuration file
├── requirements.txt     # Python dependencies
├── runs/                # Output directory for experiments
│   ├── checkpoints/     # Model checkpoints
│   └── logs/           # Training logs
└── README.md           # This file
```

---

## Installation

### Prerequisites
- Python 3.9+
- CUDA-compatible GPU (recommended for training)

### Setup
1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd Multimodal_NN_System
   ```

2. **Create virtual environment:**
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On Linux/Mac:
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Verify installation:**
   ```bash
   python -c "import torch; print(f'PyTorch version: {torch.__version__}')"
   ```

---

## Configuration

The system uses a YAML configuration file (`config.yaml`) for all parameters:

```yaml
data:
  csv_path: "data/annotations.csv"    # Path to CSV with labels and features
  img_root: "data/images"             # Root directory for images
  filename_col: "filename"            # CSV column name for image filenames
  label_col: "label"                  # CSV column name for labels
  val_ratio: 0.1                      # Validation set ratio
  test_ratio: 0.2                     # Test set ratio

transforms:
  image_size: 224                     # Input image size
  crop_scale: [0.8, 1.0]             # Random crop scale range
  hflip_prob: 0.5                     # Horizontal flip probability

training:
  batch_size: 32                      # Training batch size
  num_workers: 4                      # Data loading workers
  epochs: 30                          # Maximum training epochs
  lr: 0.001                          # Learning rate
  weight_decay: 1e-4                 # Weight decay
  label_smoothing: 0.0               # Label smoothing factor
  grad_clip: 1.0                     # Gradient clipping value
  save_every: 5                      # Save checkpoint every N epochs
  early_stop_patience: 8             # Early stopping patience
  use_class_weights: true            # Use class weights for imbalanced data

seed: 42                             # Random seed for reproducibility
```

---

## Usage

### Training

1. **Prepare your data:**
   - Place images in the `data/images/` directory
   - Create a CSV file with annotations and features
   - Update `config.yaml` with correct paths

2. **Start training:**
   ```bash
   python main.py --config config.yaml --run-dir runs/experiment_1
   ```

3. **Training options:**
   ```bash
   # Use strict mode (fail on missing data)
   python main.py --strict
   
   # Override device
   python main.py --device cpu
   
   # Custom run directory
   python main.py --run-dir runs/my_experiment
   ```

### Evaluation

After training, evaluate the model:
```bash
python main.py --config config.yaml --run-dir runs/experiment_1 --eval-only
```

### Command Line Arguments

- `--config`: Path to YAML config file (default: `config.yaml`)
- `--run-dir`: Directory to save outputs (default: `runs/default`)
- `--device`: Device override (`cpu` or `cuda`)
- `--strict`: Strict mode - fail on missing images or unseen labels

---

## Outputs & Logs

### Directory Structure
```
runs/experiment_name/
├── checkpoints/
│   ├── best_model.pth          # Best model checkpoint
│   └── checkpoint_epoch_N.pth  # Periodic checkpoints
├── logs/
│   ├── training.log            # Training progress logs
│   └── console.log            # Console output logs
└── metadata.json               # Experiment metadata
```

### Logging
- **Console output**: Real-time training progress
- **File logs**: Detailed JSON logs for analysis
- **Metrics**: Loss, accuracy, and validation scores
- **Checkpoints**: Best model and periodic saves

---

## Tips & Best Practices

### Data Preparation
- Ensure image filenames in CSV match actual files
- Use consistent image formats (JPEG/PNG)
- Normalize numeric features to similar scales
- Balance class distribution if possible

### Training
- Start with small datasets to verify setup
- Monitor validation loss for overfitting
- Adjust learning rate based on loss curves
- Use early stopping to prevent overfitting




### Performance
- Use GPU for faster training
- Adjust `num_workers` based on your system
- Monitor memory usage with large batch sizes

---

## Extending the Project

### Custom Image Encoders
Replace `SimpleCNNEncoder` with pretrained models:
```python
# In model.py
from torchvision import models

class PretrainedEncoder(nn.Module):
    def __init__(self, out_dim=128):
        super().__init__()
        self.backbone = models.resnet18(pretrained=True)
        self.backbone.fc = nn.Linear(512, out_dim)
    
    def forward(self, x):
        return self.backbone(x)
```

### Adding New Features
- **New data types**: Extend `MultiModalDataset`
- **Custom transforms**: Modify `image_transforms.py`
- **Additional metrics**: Update `evaluator.py`

### Hyperparameter Tuning
- Use different learning rates and batch sizes
- Experiment with different model architectures
- Try various data augmentation strategies

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## Contact

For questions, issues, or contributions:
- **Issues**: Create a GitHub issue
- **Contributions**: Submit a pull request
- **Questions**: Open a discussion

---

## Acknowledgments

- Built with PyTorch and torchvision
- Inspired by modern multimodal learning approaches
- Designed for manufacturing quality control applications

---

## Citation

If you use this code in your research, please cite:
```bibtex
@software{multimodal_nn_system,
  title={Multimodal Neural Network for Manufacturing Defect Detection},
  author={Pooya},
  year={2024},
  url={https://github.com/PouyaNF}
}
```
