"""
Training script for ResNet18-BiLSTM Audio Deepfake Detection Model
Includes adversarial training and robust detection
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
from pathlib import Path
import json
import logging
from tqdm import tqdm
from datetime import datetime

from model import ResNet18BiLSTMDetector, AdversarialRobustDetector


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class AudioSpectrogramDataset(Dataset):
    """
    Dataset for audio spectrograms
    Expects spectrograms to be pre-computed and saved as .npy files
    """
    def __init__(self, data_dir, label_file, augment=False):
        """
        Args:
            data_dir: Directory containing spectrogram .npy files
            label_file: JSON file with format {'filename': label}
            augment: Whether to apply data augmentation
        """
        self.data_dir = Path(data_dir)
        self.augment = augment
        
        with open(label_file, 'r') as f:
            self.labels = json.load(f)
        
        self.file_list = list(self.labels.keys())
        
    def __len__(self):
        return len(self.file_list)
    
    def __getitem__(self, idx):
        filename = self.file_list[idx]
        spec_path = self.data_dir / f"{filename}.npy"
        
        # Load spectrogram
        spectrogram = np.load(spec_path).astype(np.float32)
        
        # Ensure shape is (seq_length, height, width)
        if spectrogram.ndim == 2:
            # Add channel dimension if needed
            spectrogram = np.expand_dims(spectrogram, axis=0)
        
        # Apply augmentation
        if self.augment:
            spectrogram = self._augment_spectrogram(spectrogram)
        
        # Normalize
        spectrogram = (spectrogram - spectrogram.mean()) / (spectrogram.std() + 1e-8)
        
        label = self.labels[filename]
        
        return torch.FloatTensor(spectrogram), torch.LongTensor([label])[0]
    
    def _augment_spectrogram(self, spec):
        """Apply data augmentation to spectrogram"""
        # Time masking
        if np.random.random() > 0.5:
            time_mask_param = spec.shape[-1] // 4
            t0 = np.random.randint(0, time_mask_param)
            t = np.random.randint(t0, time_mask_param)
            t0 = np.random.randint(0, spec.shape[-1] - t)
            spec[:, :, t0:t0 + t] = 0
        
        # Frequency masking
        if np.random.random() > 0.5:
            freq_mask_param = spec.shape[-2] // 4
            f0 = np.random.randint(0, freq_mask_param)
            f = np.random.randint(f0, freq_mask_param)
            f0 = np.random.randint(0, spec.shape[-2] - f)
            spec[:, f0:f0 + f, :] = 0
        
        # Pitch shifting simulation
        if np.random.random() > 0.5:
            shift = np.random.randint(-5, 5)
            spec = np.roll(spec, shift, axis=-2)
        
        return spec


class AdversarialAugmentor:
    """
    Generate adversarial examples for robust training
    """
    def __init__(self, epsilon=0.1):
        self.epsilon = epsilon
    
    def fgsm_attack(self, spectrogram, target, model, loss_fn):
        """
        Fast Gradient Sign Method attack
        """
        spectrogram.requires_grad = True
        
        output = model(spectrogram.unsqueeze(0))
        loss = loss_fn(output, target.unsqueeze(0))
        
        loss.backward()
        
        perturbed_spec = spectrogram + self.epsilon * spectrogram.grad.sign()
        
        return perturbed_spec.detach()
    
    def add_gaussian_noise(self, spectrogram, noise_factor=0.1):
        """Add Gaussian noise"""
        noise = torch.randn_like(spectrogram) * noise_factor
        return spectrogram + noise
    
    def time_stretch(self, spectrogram, stretch_factor=1.1):
        """Simulate time stretching"""
        # Simple implementation: repeat or skip frames
        if stretch_factor > 1.0:
            indices = np.linspace(0, spectrogram.shape[1] - 1, 
                                 int(spectrogram.shape[1] / stretch_factor)).astype(int)
        else:
            indices = np.linspace(0, spectrogram.shape[1] - 1, 
                                 int(spectrogram.shape[1] * stretch_factor)).astype(int)
        return spectrogram[:, indices, :]


class Trainer:
    """
    Trainer class for the audio deepfake detection model
    """
    def __init__(self, model, device, learning_rate=1e-3, use_adversarial=True):
        self.model = model.to(device)
        self.device = device
        self.use_adversarial = use_adversarial
        
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=5, verbose=True
        )
        
        self.augmentor = AdversarialAugmentor(epsilon=0.05)
        self.train_losses = []
        self.val_losses = []
        
    def train_epoch(self, train_loader):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        progress_bar = tqdm(train_loader, desc="Training")
        
        for batch_idx, (spectrograms, labels) in enumerate(progress_bar):
            spectrograms = spectrograms.to(self.device)
            labels = labels.to(self.device)
            
            self.optimizer.zero_grad()
            
            if self.use_adversarial and isinstance(self.model, AdversarialRobustDetector):
                # Standard training
                outputs = self.model.base_model(spectrograms)
                loss = self.criterion(outputs, labels)
                
                # Adversarial training on a subset of batch
                if batch_idx % 2 == 0:
                    adv_specs = self.augmentor.add_gaussian_noise(spectrograms, noise_factor=0.05)
                    adv_outputs = self.model.base_model(adv_specs)
                    adv_loss = self.criterion(adv_outputs, labels)
                    loss = loss + 0.3 * adv_loss
            else:
                outputs = self.model(spectrograms)
                loss = self.criterion(outputs, labels)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            progress_bar.set_postfix({
                'loss': loss.item(),
                'acc': correct / total
            })
        
        epoch_loss = total_loss / len(train_loader)
        epoch_acc = correct / total
        self.train_losses.append(epoch_loss)
        
        return epoch_loss, epoch_acc
    
    def validate(self, val_loader):
        """Validate the model"""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for spectrograms, labels in tqdm(val_loader, desc="Validating"):
                spectrograms = spectrograms.to(self.device)
                labels = labels.to(self.device)
                
                if isinstance(self.model, AdversarialRobustDetector):
                    outputs = self.model.base_model(spectrograms)
                else:
                    outputs = self.model(spectrograms)
                
                loss = self.criterion(outputs, labels)
                
                total_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        epoch_loss = total_loss / len(val_loader)
        epoch_acc = correct / total
        self.val_losses.append(epoch_loss)
        
        return epoch_loss, epoch_acc
    
    def train(self, train_loader, val_loader, epochs=50, save_dir="./checkpoints"):
        """Train the model for multiple epochs"""
        Path(save_dir).mkdir(exist_ok=True)
        
        best_val_loss = float('inf')
        patience_counter = 0
        max_patience = 10
        
        logger.info(f"Starting training for {epochs} epochs")
        logger.info(f"Using adversarial training: {self.use_adversarial}")
        
        for epoch in range(epochs):
            train_loss, train_acc = self.train_epoch(train_loader)
            val_loss, val_acc = self.validate(val_loader)
            
            self.scheduler.step(val_loss)
            
            logger.info(f"Epoch {epoch+1}/{epochs}")
            logger.info(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
            logger.info(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                checkpoint = {
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_loss': val_loss,
                    'val_acc': val_acc,
                }
                torch.save(checkpoint, f"{save_dir}/best_model.pt")
                logger.info(f"Saved best model with val_loss: {val_loss:.4f}")
            else:
                patience_counter += 1
                if patience_counter >= max_patience:
                    logger.info(f"Early stopping at epoch {epoch+1}")
                    break
        
        logger.info("Training completed")
        
        # Save training history
        history = {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses
        }
        with open(f"{save_dir}/training_history.json", 'w') as f:
            json.dump(history, f)


def create_dummy_dataset(data_dir, num_samples=100):
    """Create dummy dataset for testing"""
    Path(data_dir).mkdir(exist_ok=True)
    
    labels = {}
    for i in range(num_samples):
        # Create random spectrogram (seq_length, height, width)
        spec = np.random.randn(64, 128, 128).astype(np.float32)
        np.save(f"{data_dir}/sample_{i}.npy", spec)
        
        # Random label: 0 (real) or 1 (fake)
        labels[f"sample_{i}"] = np.random.randint(0, 2)
    
    with open(f"{data_dir}/labels.json", 'w') as f:
        json.dump(labels, f)
    
    return labels


if __name__ == "__main__":
    # Configuration
    BATCH_SIZE = 16
    LEARNING_RATE = 1e-3
    EPOCHS = 50
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    logger.info(f"Using device: {DEVICE}")
    
    # Create dummy data for testing (replace with your actual data)
    train_dir = "./data/train"
    val_dir = "./data/val"
    
    logger.info("Creating dummy datasets for testing...")
    create_dummy_dataset(train_dir, num_samples=100)
    create_dummy_dataset(val_dir, num_samples=30)
    
    # Create datasets
    train_dataset = AudioSpectrogramDataset(
        data_dir=train_dir,
        label_file=f"{train_dir}/labels.json",
        augment=True
    )
    val_dataset = AudioSpectrogramDataset(
        data_dir=val_dir,
        label_file=f"{val_dir}/labels.json",
        augment=False
    )
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, 
                             shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, 
                           shuffle=False, num_workers=4)
    
    # Initialize model and trainer
    model = AdversarialRobustDetector(num_classes=2)
    trainer = Trainer(model, device=DEVICE, learning_rate=LEARNING_RATE, 
                     use_adversarial=True)
    
    # Train
    trainer.train(train_loader, val_loader, epochs=EPOCHS)
    
    logger.info("Training pipeline completed!")
