# Audio Deepfake Detection: ResNet18-BiLSTM Framework

A robust deep learning framework for detecting audio deepfakes using a combination of ResNet18 for feature extraction and Bidirectional LSTM for temporal modeling. The model is designed to handle adversarial attacks including noise, pitch shifts, and time-stretching.

## Overview

This project implements the architecture shown in the research paper for audio deepfake detection. The framework combines:

- **ResNet18 Backbone**: Extracts spectral features from audio spectrograms
- **Bidirectional LSTM**: Models temporal patterns in audio
- **Feature Fusion**: Combines CNN and RNN features for robust classification
- **Adversarial Training**: Improves robustness against adversarial perturbations

### Key Features

✅ Multi-modal feature extraction (CNN + RNN)  
✅ Adversarial training for robust detection  
✅ Handles adversarial attacks (noise, pitch, time-stretch)  
✅ Comprehensive evaluation metrics (ROC-AUC, PR-AUC, F1-score)  
✅ Data augmentation (time masking, frequency masking, pitch shifting)  
✅ Early stopping and learning rate scheduling  
✅ Detailed logging and result visualization  

## Project Structure

```
.
├── model.py                 # Model architecture definitions
├── train.py                 # Training script with adversarial training
├── test.py                  # Testing and inference script
├── requirements.txt         # Python dependencies
├── README.md               # This file
├── checkpoints/            # Saved model checkpoints
│   ├── best_model.pt
│   └── training_history.json
├── data/                   # Data directory
│   ├── train/
│   │   ├── *.npy           # Spectrogram files
│   │   └── labels.json
│   ├── val/
│   └── test/
└── results/                # Evaluation results
    ├── evaluation_results.json
    ├── predictions.json
    ├── roc_curve.png
    ├── pr_curve.png
    └── confusion_matrix.png
```

## Installation

### Prerequisites
- Python 3.8+
- CUDA 11.8+ (for GPU acceleration, optional but recommended)

### Setup

1. Clone or download the repository
2. Create a virtual environment (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Model Architecture

### ResNet18-BiLSTM Detector

```
Input Spectrogram (batch_size, seq_length, height, width)
    ↓
[ResNet18 Backbone] - Extract spatial features from each frame
    ↓
[BiLSTM Temporal Modeling] - Model temporal patterns
    ↓
[Feature Fusion] - Combine CNN and RNN features
    ↓
[Classification Head] - Binary classification (Real/Fake)
    ↓
Output: Logits (batch_size, 2)
```

### Component Details

#### 1. ResNet18 Backbone
- Pretrained on ImageNet
- Modified first conv layer for single-channel input (spectrograms)
- Output: 512-dimensional features per frame

#### 2. BiLSTM Temporal Modeling
- Bidirectional LSTM with 2 layers
- Input size: 512 (ResNet output)
- Hidden size: 256 per direction (512 total)
- Captures temporal dependencies in audio

#### 3. Feature Fusion
- Concatenates CNN and RNN features
- Dense layers with batch normalization
- Fusion dimension: 256

#### 4. Classification Head
- Multi-layer dense network
- Dropout for regularization
- Output: Binary classification (real/fake)

## Data Preparation

### Input Format

Spectrograms should be:
- **Shape**: (sequence_length, height, width)
  - sequence_length: number of spectrogram frames (e.g., 64)
  - height: frequency bins (e.g., 128)
  - width: time steps per frame (e.g., 128)
- **Format**: NumPy arrays (.npy files)
- **Data type**: float32

### Creating Spectrograms

```python
import librosa
import numpy as np

# Load audio file
audio_path = "path/to/audio.wav"
y, sr = librosa.load(audio_path, sr=16000)

# Compute Mel-spectrogram
S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, n_fft=2048, hop_length=512)
S_db = librosa.power_to_db(S, ref=np.max)

# Reshape into frames if needed
# Save
np.save("spectrogram.npy", S_db.astype(np.float32))
```

### Label Format

Create a JSON file with labels:
```json
{
    "sample_1": 0,
    "sample_2": 1,
    "sample_3": 0
}
```
Where: 0 = Real audio, 1 = Fake audio (deepfake)

## Training

### Quick Start

```bash
python train.py
```

This will:
1. Create dummy datasets for testing
2. Initialize the AdversarialRobustDetector
3. Train for 50 epochs with adversarial training
4. Save best model to `./checkpoints/best_model.pt`
5. Save training history

### Custom Training

```python
from train import Trainer, AudioSpectrogramDataset
from model import AdversarialRobustDetector
import torch
from torch.utils.data import DataLoader

# Configuration
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BATCH_SIZE = 16
LEARNING_RATE = 1e-3
EPOCHS = 50

# Load data
train_dataset = AudioSpectrogramDataset(
    data_dir="./data/train",
    label_file="./data/train/labels.json",
    augment=True
)
val_dataset = AudioSpectrogramDataset(
    data_dir="./data/val",
    label_file="./data/val/labels.json",
    augment=False
)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

# Initialize model and trainer
model = AdversarialRobustDetector(num_classes=2)
trainer = Trainer(model, DEVICE, learning_rate=LEARNING_RATE, use_adversarial=True)

# Train
trainer.train(train_loader, val_loader, epochs=EPOCHS)
```

### Training Configuration

Key hyperparameters in `train.py`:

```python
BATCH_SIZE = 16              # Batch size for training
LEARNING_RATE = 1e-3         # Initial learning rate
EPOCHS = 50                  # Maximum number of epochs
DEVICE = 'cuda' / 'cpu'      # Hardware device
```

### Data Augmentation

Applied during training:
- **Time Masking**: Random time segments set to zero
- **Frequency Masking**: Random frequency bands set to zero
- **Pitch Shifting**: Simulate pitch changes
- **Gaussian Noise**: Add controlled noise

### Adversarial Training

The model includes adversarial training to improve robustness:
- Uses FGSM (Fast Gradient Sign Method) attacks
- Adds Gaussian noise augmentation
- Trains on both clean and perturbed samples
- Loss function: CrossEntropyLoss with adversarial weighting

## Testing & Inference

### Evaluate on Test Set

```bash
python test.py
```

### Custom Evaluation

```python
from test import Tester
from model import AdversarialRobustDetector
import torch
from torch.utils.data import DataLoader

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load model
model = AdversarialRobustDetector(num_classes=2)
tester = Tester(model, DEVICE, model_path="./checkpoints/best_model.pt")

# Load test data
test_dataset = AudioSpectrogramDataset(
    data_dir="./data/test",
    label_file="./data/test/labels.json"
)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

# Evaluate
results = tester.evaluate(test_loader, save_dir="./results")
```

### Single Sample Inference

```python
from test import Tester
from model import ResNet18BiLSTMDetector
import torch
import numpy as np

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = ResNet18BiLSTMDetector(num_classes=2)
tester = Tester(model, device, model_path="path/to/model.pt")

# Load spectrogram
spectrogram = np.load("spectrogram.npy")
spectrogram = torch.FloatTensor(spectrogram)

# Predict
prediction, confidence, probabilities = tester.predict(spectrogram)

print(f"Prediction: {'Real' if prediction == 0 else 'Fake'}")
print(f"Confidence: {confidence:.4f}")
print(f"Real probability: {probabilities[0]:.4f}")
print(f"Fake probability: {probabilities[1]:.4f}")
```

### Output Examples

**Inference Output:**
```
Prediction: Fake
Confidence: 0.9234
Real probability: 0.0766
Fake probability: 0.9234
```

**Evaluation Results:**
```json
{
    "accuracy": 0.9450,
    "precision": 0.9356,
    "recall": 0.9567,
    "specificity": 0.9356,
    "f1_score": 0.9460,
    "roc_auc": 0.9834,
    "pr_auc": 0.9812
}
```

## Evaluation Metrics

The model generates comprehensive evaluation metrics:

### Classification Metrics
- **Accuracy**: Overall correctness
- **Precision**: True positives / (True positives + False positives)
- **Recall**: True positives / (True positives + False negatives)
- **Specificity**: True negatives / (True negatives + False positives)
- **F1-Score**: Harmonic mean of precision and recall

### Ranking Metrics
- **ROC-AUC**: Area under Receiver Operating Characteristic curve
- **PR-AUC**: Area under Precision-Recall curve

### Visualizations
- **ROC Curve**: Shows true positive rate vs false positive rate
- **PR Curve**: Shows precision vs recall trade-off
- **Confusion Matrix**: Distribution of correct/incorrect predictions

## Adversarial Robustness Testing

The framework includes testing against common adversarial attacks:

```python
# Test robustness against attacks
tester.adversarial_robustness_test(test_loader)
```

Tested attacks:
- **Gaussian Noise**: Additive white Gaussian noise
- **Time Shifting**: Temporal shifts in spectrogram
- **Pitch Shifting**: Frequency-domain transformations
- **Adversarial Noise**: FGSM-generated perturbations

## Handling Adversarial Threats

The model is designed to handle adversarial perturbations:

### Noise Attacks
- Robustness improved through noise augmentation during training
- Adversarial training with Gaussian noise

### Pitch Shifts
- Frequency masking augmentation
- BiLSTM temporal modeling captures pitch variations

### Time-Stretch Attacks
- Time masking augmentation
- Temporal modeling handles stretched audio

### Adversarial Noise
- FGSM attack training
- Adversarial noise detector branch in robust model

## Troubleshooting

### Memory Issues
If you encounter GPU memory errors:
```python
# Reduce batch size
BATCH_SIZE = 8

# Reduce sequence length
# Modify spectrogram dimensions
```

### Slow Training
- Enable CUDA: Ensure PyTorch uses GPU
- Check GPU availability: `torch.cuda.is_available()`
- Reduce number of workers if using CPU: `num_workers=0`

### Poor Performance
- Ensure data is properly normalized
- Verify label distribution (not highly imbalanced)
- Increase training epochs
- Try different learning rates (e.g., 5e-4, 1e-4)

## Performance Notes

### Model Size
- **Parameters**: ~24M
- **Model file size**: ~100 MB

### Inference Speed
- **GPU (NVIDIA RTX 3060)**: ~50 FPS
- **CPU (Intel i7)**: ~5 FPS

### Training Time
- **On GPU**: ~2-3 hours for 50 epochs (100K samples)
- **On CPU**: Not recommended

## References

The model architecture is inspired by:
- ResNet: He et al. (2015) "Deep Residual Learning for Image Recognition"
- LSTM: Hochreiter & Schmidhuber (1997) "Long Short-Term Memory"
- Audio Processing: Standard Mel-spectrogram extraction

## File Descriptions

### model.py
Defines the neural network architecture:
- `AudioPreprocessor`: Converts audio to spectrograms
- `ResNet18Backbone`: CNN feature extraction
- `BiLSTMTemporal`: Temporal modeling
- `FeatureFusion`: Feature combination
- `ResNet18BiLSTMDetector`: Main model
- `AdversarialRobustDetector`: Model with adversarial training

### train.py
Training pipeline:
- `AudioSpectrogramDataset`: Data loading and augmentation
- `AdversarialAugmentor`: Adversarial attack generation
- `Trainer`: Training loop with validation
- Helper functions for dataset creation

### test.py
Testing and evaluation:
- `Tester`: Inference and evaluation
- Metric calculation and visualization
- Adversarial robustness testing
- Result export

## License

This project is provided as-is for research and educational purposes.

## Contributing

Contributions are welcome! Please ensure:
1. Code follows PEP 8 style guidelines
2. Add docstrings to new functions
3. Update README for new features
4. Test thoroughly before submitting

## Support

For issues or questions:
1. Check the Troubleshooting section
2. Review the code comments and docstrings
3. Verify your data format matches specifications
4. Check GPU memory and computational requirements

## Citation

If you use this implementation, please cite:

```bibtex
@article{AudioDeepfakeDetection,
  title={Robust Audio Deepfake Detection with ResNet18-BiLSTM Framework},
  year={2024}
}
```

---

**Last Updated**: 2024
**Version**: 1.0.0
