"""
Testing and inference script for ResNet18-BiLSTM Audio Deepfake Detection
"""

import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path
import json
import logging
from sklearn.metrics import (
    confusion_matrix, classification_report, roc_auc_score, 
    roc_curve, auc, precision_recall_curve
)
import matplotlib.pyplot as plt
from tqdm import tqdm

from model import ResNet18BiLSTMDetector, AdversarialRobustDetector
from train import AudioSpectrogramDataset

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class Tester:
    """
    Testing class for evaluating the model
    """
    def __init__(self, model, device, model_path=None):
        self.model = model.to(device)
        self.device = device
        
        if model_path:
            self.load_model(model_path)
        
        self.model.eval()
    
    def load_model(self, model_path):
        """Load model from checkpoint"""
        logger.info(f"Loading model from {model_path}")
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        logger.info("Model loaded successfully")
    
    def predict(self, spectrogram):
        """
        Predict on a single spectrogram
        Args:
            spectrogram: Tensor of shape (seq_length, height, width) or (1, seq_length, height, width)
        Returns:
            prediction: 0 (real) or 1 (fake)
            confidence: Confidence score
            probabilities: Probabilities for both classes
        """
        if spectrogram.dim() == 3:
            spectrogram = spectrogram.unsqueeze(0)
        
        spectrogram = spectrogram.to(self.device)
        
        with torch.no_grad():
            if isinstance(self.model, AdversarialRobustDetector):
                outputs = self.model.base_model(spectrogram)
            else:
                outputs = self.model(spectrogram)
            
            probabilities = F.softmax(outputs, dim=1)
            confidence, prediction = torch.max(probabilities, 1)
        
        return prediction.item(), confidence.item(), probabilities.cpu().numpy()[0]
    
    def predict_batch(self, spectrograms):
        """
        Predict on a batch of spectrograms
        Args:
            spectrograms: Tensor of shape (batch_size, seq_length, height, width)
        Returns:
            predictions: Array of predictions
            confidences: Array of confidence scores
            all_probabilities: Array of probabilities
        """
        spectrograms = spectrograms.to(self.device)
        
        with torch.no_grad():
            if isinstance(self.model, AdversarialRobustDetector):
                outputs = self.model.base_model(spectrograms)
            else:
                outputs = self.model(spectrograms)
            
            probabilities = F.softmax(outputs, dim=1)
            confidences, predictions = torch.max(probabilities, 1)
        
        return (predictions.cpu().numpy(), confidences.cpu().numpy(), 
                probabilities.cpu().numpy())
    
    def evaluate(self, test_loader, save_dir="./results"):
        """
        Comprehensive evaluation on test set
        """
        Path(save_dir).mkdir(exist_ok=True)
        
        all_predictions = []
        all_confidences = []
        all_probabilities = []
        all_labels = []
        
        logger.info("Running evaluation on test set...")
        
        with torch.no_grad():
            for spectrograms, labels in tqdm(test_loader, desc="Evaluating"):
                predictions, confidences, probabilities = self.predict_batch(spectrograms)
                
                all_predictions.extend(predictions)
                all_confidences.extend(confidences)
                all_probabilities.extend(probabilities)
                all_labels.extend(labels.numpy())
        
        all_predictions = np.array(all_predictions)
        all_confidences = np.array(all_confidences)
        all_probabilities = np.array(all_probabilities)
        all_labels = np.array(all_labels)
        
        # Calculate metrics
        accuracy = np.mean(all_predictions == all_labels)
        
        # Confusion matrix
        cm = confusion_matrix(all_labels, all_predictions)
        tn, fp, fn, tp = cm.ravel()
        
        # Calculate additional metrics
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        # ROC-AUC
        roc_auc = roc_auc_score(all_labels, all_probabilities[:, 1])
        fpr, tpr, _ = roc_curve(all_labels, all_probabilities[:, 1])
        
        # Precision-Recall curve
        precision_curve, recall_curve, _ = precision_recall_curve(all_labels, all_probabilities[:, 1])
        pr_auc = auc(recall_curve, precision_curve)
        
        # Log results
        logger.info("=" * 60)
        logger.info("EVALUATION RESULTS")
        logger.info("=" * 60)
        logger.info(f"Accuracy: {accuracy:.4f}")
        logger.info(f"Precision: {precision:.4f}")
        logger.info(f"Recall: {recall:.4f}")
        logger.info(f"Specificity: {specificity:.4f}")
        logger.info(f"F1-Score: {f1_score:.4f}")
        logger.info(f"ROC-AUC: {roc_auc:.4f}")
        logger.info(f"PR-AUC: {pr_auc:.4f}")
        logger.info("-" * 60)
        logger.info("Confusion Matrix:")
        logger.info(f"True Negatives:  {tn}")
        logger.info(f"False Positives: {fp}")
        logger.info(f"False Negatives: {fn}")
        logger.info(f"True Positives:  {tp}")
        logger.info("=" * 60)
        
        # Classification report
        logger.info("\nDetailed Classification Report:")
        logger.info(classification_report(all_labels, all_predictions, 
                                         target_names=['Real', 'Fake']))
        
        # Save results
        results = {
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'specificity': float(specificity),
            'f1_score': float(f1_score),
            'roc_auc': float(roc_auc),
            'pr_auc': float(pr_auc),
            'confusion_matrix': cm.tolist()
        }
        
        with open(f"{save_dir}/evaluation_results.json", 'w') as f:
            json.dump(results, f, indent=4)
        
        # Save predictions
        predictions_data = {
            'predictions': all_predictions.tolist(),
            'confidences': all_confidences.tolist(),
            'probabilities': all_probabilities.tolist(),
            'ground_truth': all_labels.tolist()
        }
        
        with open(f"{save_dir}/predictions.json", 'w') as f:
            json.dump(predictions_data, f)
        
        # Plot ROC curve
        self._plot_roc_curve(fpr, tpr, roc_auc, save_dir)
        
        # Plot Precision-Recall curve
        self._plot_pr_curve(precision_curve, recall_curve, pr_auc, save_dir)
        
        # Plot confusion matrix
        self._plot_confusion_matrix(cm, save_dir)
        
        return results
    
    def _plot_roc_curve(self, fpr, tpr, auc_score, save_dir):
        """Plot ROC curve"""
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {auc_score:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve')
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        plt.savefig(f"{save_dir}/roc_curve.png", dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"ROC curve saved to {save_dir}/roc_curve.png")
    
    def _plot_pr_curve(self, precision_curve, recall_curve, auc_score, save_dir):
        """Plot Precision-Recall curve"""
        plt.figure(figsize=(8, 6))
        plt.plot(recall_curve, precision_curve, color='blue', lw=2,
                label=f'PR curve (AUC = {auc_score:.3f})')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve')
        plt.legend(loc="upper right")
        plt.grid(alpha=0.3)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.savefig(f"{save_dir}/pr_curve.png", dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"PR curve saved to {save_dir}/pr_curve.png")
    
    def _plot_confusion_matrix(self, cm, save_dir):
        """Plot confusion matrix"""
        import seaborn as sns
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Real', 'Fake'],
                   yticklabels=['Real', 'Fake'])
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.title('Confusion Matrix')
        plt.tight_layout()
        plt.savefig(f"{save_dir}/confusion_matrix.png", dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Confusion matrix saved to {save_dir}/confusion_matrix.png")
    
    def adversarial_robustness_test(self, test_loader, save_dir="./results"):
        """
        Test robustness against adversarial attacks
        """
        logger.info("Testing adversarial robustness...")
        
        attacks = {
            'clean': lambda x: x,
            'gaussian_noise': lambda x: x + torch.randn_like(x) * 0.1,
            'time_shift': lambda x: torch.roll(x, shifts=5, dims=2),
        }
        
        results = {}
        
        for attack_name, attack_fn in attacks.items():
            predictions = []
            labels = []
            
            with torch.no_grad():
                for spectrograms, batch_labels in tqdm(test_loader, 
                                                       desc=f"Testing {attack_name}"):
                    # Apply attack
                    perturbed = attack_fn(spectrograms)
                    
                    # Predict
                    batch_predictions, _, _ = self.predict_batch(perturbed)
                    
                    predictions.extend(batch_predictions)
                    labels.extend(batch_labels.numpy())
            
            predictions = np.array(predictions)
            labels = np.array(labels)
            accuracy = np.mean(predictions == labels)
            
            results[attack_name] = {'accuracy': float(accuracy)}
            logger.info(f"{attack_name} accuracy: {accuracy:.4f}")
        
        # Save results
        with open(f"{save_dir}/adversarial_robustness.json", 'w') as f:
            json.dump(results, f, indent=4)
        
        return results


def demo_inference():
    """
    Demonstration of single sample inference
    """
    logger.info("Running inference demo...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ResNet18BiLSTMDetector(num_classes=2)
    tester = Tester(model, device)
    
    # Create dummy spectrogram
    dummy_spec = torch.randn(64, 128, 128)
    
    prediction, confidence, probabilities = tester.predict(dummy_spec)
    
    class_names = ['Real', 'Fake']
    logger.info(f"Prediction: {class_names[prediction]}")
    logger.info(f"Confidence: {confidence:.4f}")
    logger.info(f"Real: {probabilities[0]:.4f}, Fake: {probabilities[1]:.4f}")


if __name__ == "__main__":
    # Run demo
    demo_inference()
    
    # For full evaluation with test data:
    # device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # model = AdversarialRobustDetector(num_classes=2)
    # tester = Tester(model, device, model_path="./checkpoints/best_model.pt")
    # 
    # test_dataset = AudioSpectrogramDataset(
    #     data_dir="./data/test",
    #     label_file="./data/test/labels.json"
    # )
    # test_loader = torch.utils.data.DataLoader(
    #     test_dataset, batch_size=16, shuffle=False, num_workers=4
    # )
    # 
    # # Run evaluation
    # results = tester.evaluate(test_loader)
    # 
    # # Test adversarial robustness
    # tester.adversarial_robustness_test(test_loader)
