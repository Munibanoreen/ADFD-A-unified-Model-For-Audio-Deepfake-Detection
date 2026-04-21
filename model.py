"""
ResNet18-BiLSTM Audio Deepfake Detection Model
Combines spectrogram-based feature extraction with temporal modeling
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class AudioPreprocessor(nn.Module):
    """
    Audio preprocessing module for converting raw audio to spectrograms
    """
    def __init__(self, sample_rate=16000, n_mels=128, n_fft=2048, hop_length=512):
        super(AudioPreprocessor, self).__init__()
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        
    def forward(self, waveform):
        """
        Args:
            waveform: Tensor of shape (batch_size, audio_length)
        Returns:
            mel_spectrogram: Tensor of shape (batch_size, n_mels, time_steps)
        """
        # This would be implemented with torchaudio's MelSpectrogram
        # For now, returning placeholder
        return waveform


class ResNet18Backbone(nn.Module):
    """
    ResNet18 backbone for feature extraction from spectrograms
    """
    def __init__(self, pretrained=True):
        super(ResNet18Backbone, self).__init__()
        
        # Load pretrained ResNet18
        self.resnet = models.resnet18(pretrained=pretrained)
        
        # Modify first conv layer to accept single channel (spectrogram)
        self.resnet.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        
        # Remove the final fc layer
        self.resnet = nn.Sequential(*list(self.resnet.children())[:-1])
        
        self.feature_dim = 512
        
    def forward(self, x):
        """
        Args:
            x: Tensor of shape (batch_size, 1, height, width)
        Returns:
            features: Tensor of shape (batch_size, 512, 1, 1)
        """
        return self.resnet(x)


class BiLSTMTemporal(nn.Module):
    """
    Bidirectional LSTM for temporal modeling
    """
    def __init__(self, input_size=512, hidden_size=256, num_layers=2, dropout=0.3):
        super(BiLSTMTemporal, self).__init__()
        
        self.bilstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
            bidirectional=True
        )
        
        self.hidden_size = hidden_size
        
    def forward(self, x):
        """
        Args:
            x: Tensor of shape (batch_size, seq_length, input_size)
        Returns:
            output: Tensor of shape (batch_size, seq_length, hidden_size*2)
        """
        output, (h_n, c_n) = self.bilstm(x)
        return output


class FeatureFusion(nn.Module):
    """
    Feature fusion module to combine ResNet and BiLSTM features
    """
    def __init__(self, resnet_dim=512, bilstm_dim=512, fusion_dim=256):
        super(FeatureFusion, self).__init__()
        
        self.fusion_fc = nn.Sequential(
            nn.Linear(resnet_dim + bilstm_dim, fusion_dim),
            nn.BatchNorm1d(fusion_dim),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
    def forward(self, resnet_feat, bilstm_feat):
        """
        Args:
            resnet_feat: Tensor of shape (batch_size, resnet_dim)
            bilstm_feat: Tensor of shape (batch_size, bilstm_dim)
        Returns:
            fused_feat: Tensor of shape (batch_size, fusion_dim)
        """
        combined = torch.cat([resnet_feat, bilstm_feat], dim=1)
        return self.fusion_fc(combined)


class ResNet18BiLSTMDetector(nn.Module):
    """
    Complete ResNet18-BiLSTM framework for audio deepfake detection
    """
    def __init__(self, num_classes=2, resnet_pretrained=True):
        super(ResNet18BiLSTMDetector, self).__init__()
        
        # Feature extraction components
        self.resnet_backbone = ResNet18Backbone(pretrained=resnet_pretrained)
        self.bilstm = BiLSTMTemporal(input_size=512, hidden_size=256, num_layers=2)
        
        # Feature fusion
        self.feature_fusion = FeatureFusion(resnet_dim=512, bilstm_dim=512, fusion_dim=256)
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )
        
        self.num_classes = num_classes
        
    def forward(self, x):
        """
        Args:
            x: Tensor of shape (batch_size, seq_length, height, width)
               where each element is a spectrogram frame
        Returns:
            logits: Tensor of shape (batch_size, num_classes)
        """
        batch_size, seq_length, height, width = x.shape
        
        # Process each frame through ResNet18
        x = x.view(batch_size * seq_length, 1, height, width)
        resnet_features = self.resnet_backbone(x)
        resnet_features = resnet_features.view(batch_size * seq_length, -1)
        resnet_features = resnet_features.view(batch_size, seq_length, -1)
        
        # BiLSTM temporal modeling
        bilstm_output = self.bilstm(resnet_features)
        
        # Global average pooling on temporal dimension
        resnet_pooled = torch.mean(resnet_features, dim=1)
        bilstm_pooled = torch.mean(bilstm_output, dim=1)
        
        # Feature fusion
        fused_features = self.feature_fusion(resnet_pooled, bilstm_pooled)
        
        # Classification
        logits = self.classifier(fused_features)
        
        return logits
    
    def get_embeddings(self, x):
        """
        Get feature embeddings before classification
        """
        batch_size, seq_length, height, width = x.shape
        
        x = x.view(batch_size * seq_length, 1, height, width)
        resnet_features = self.resnet_backbone(x)
        resnet_features = resnet_features.view(batch_size * seq_length, -1)
        resnet_features = resnet_features.view(batch_size, seq_length, -1)
        
        bilstm_output = self.bilstm(resnet_features)
        
        resnet_pooled = torch.mean(resnet_features, dim=1)
        bilstm_pooled = torch.mean(bilstm_output, dim=1)
        
        fused_features = self.feature_fusion(resnet_pooled, bilstm_pooled)
        
        return fused_features


class AdversarialRobustDetector(nn.Module):
    """
    Extended model with adversarial training capabilities
    Handles adversarial perturbations: noise, pitch, time-stretch, adversarial-noise
    """
    def __init__(self, num_classes=2, resnet_pretrained=True):
        super(AdversarialRobustDetector, self).__init__()
        
        self.base_model = ResNet18BiLSTMDetector(num_classes=num_classes, 
                                                 resnet_pretrained=resnet_pretrained)
        
        # Adversarial noise detector head
        self.noise_detector = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1)
        )
        
    def forward(self, x):
        """
        Args:
            x: Tensor of shape (batch_size, seq_length, height, width)
        Returns:
            logits: Classification logits
            adversarial_score: Adversarial perturbation score
        """
        # Get embeddings from base model
        embeddings = self.base_model.get_embeddings(x)
        
        # Classification
        logits = self.base_model.classifier(embeddings)
        
        # Adversarial noise detection
        adversarial_score = self.noise_detector(embeddings)
        
        return logits, adversarial_score


if __name__ == "__main__":
    # Test the model
    model = ResNet18BiLSTMDetector(num_classes=2)
    
    # Input: batch_size=4, seq_length=64, height=128, width=128
    # Represents 64 frames of 128x128 spectrograms
    x = torch.randn(4, 64, 128, 128)
    
    output = model(x)
    print(f"Model output shape: {output.shape}")
    print(f"Number of parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Test adversarial robust detector
    robust_model = AdversarialRobustDetector(num_classes=2)
    logits, adv_score = robust_model(x)
    print(f"Logits shape: {logits.shape}")
    print(f"Adversarial score shape: {adv_score.shape}")
