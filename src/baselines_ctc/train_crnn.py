"""
CRNN (Convolutional Recurrent Neural Network) for Word Recognition
Trains on word images with corresponding text labels
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torchvision.transforms.functional as TF
from scipy.ndimage import gaussian_filter, map_coordinates
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, precision_recall_fscore_support
import seaborn as sns


# ============================================================================
# Configuration
# ============================================================================

DATA_DIR = os.environ.get("HTR_DATA_DIR", "./data")

class Config:
    # Paths
    DATASET_PATH = DATA_DIR
    IMAGES_PATH = os.path.join(DATA_DIR, "processed_word_dataset")
    LABELS_CSV = os.path.join(DATA_DIR, "words.csv")
    
    # Model checkpoints
    CHECKPOINT_DIR = os.path.join(DATA_DIR, "checkpoints")
    BEST_MODEL_PATH = os.path.join(DATA_DIR, "checkpoints/best_crnn_model.pth")
    
    # Training parameters - optimized for RTX 3070 Ti (8GB VRAM) and 102K images
    BATCH_SIZE = 192  # Increased for faster training (was 128)
    EPOCHS = 50  # Reduced epochs as larger dataset converges faster
    LEARNING_RATE = 0.0003  # Lower LR for larger dataset stability
    WEIGHT_DECAY = 1e-5
    
    # Image parameters
    IMG_HEIGHT = 64  # Fixed height
    IMG_WIDTH = None  # Variable width (will be handled in batching)
    IMG_CHANNELS = 1  # Grayscale
    MAX_WIDTH = 512  # Maximum width for images
    MIN_WIDTH = 32   # Minimum width for images
    
    # Model parameters
    NUM_LSTM_LAYERS = 2
    LSTM_HIDDEN_SIZE = 256
    
    # Training parameters
    TRAIN_SPLIT = 0.7
    VAL_SPLIT = 0.15
    TEST_SPLIT = 0.15
    
    # Data augmentation (only applied to training set)
    USE_AUGMENTATION = False  # Disabled for faster training
    AUG_ROTATION_DEGREES = 5  # Random rotation range
    AUG_BRIGHTNESS = 0.2  # Brightness factor
    AUG_CONTRAST = 0.2  # Contrast factor
    AUG_BLUR_PROB = 0.15  # Probability of applying blur (reduced)
    AUG_NOISE_PROB = 0.15  # Probability of adding noise (reduced)
    AUG_ELASTIC_PROB = 0.1  # Probability of elastic deformation (reduced)
    
    # Device
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    USE_GPU = torch.cuda.is_available()
    
    # Data loading - adaptive based on device and CPU cores
    # GPU: 8-12 workers to keep GPU fed | CPU: 4-6 workers to avoid overhead
    NUM_WORKERS = 12 if USE_GPU else 6  # Increased for better data loading throughput
    PIN_MEMORY = True if USE_GPU else False  # Only helpful with GPU
    PREFETCH_FACTOR = 2  # Prefetch batches for efficiency
    
    # Mixed precision training for speed
    USE_AMP = USE_GPU  # Automatic mixed precision (FP16)
    
    # Early stopping - adjusted for larger dataset
    PATIENCE = 10  # Slightly reduced as larger dataset shows clearer trends
    MIN_DELTA = 0.0005  # Smaller delta for finer convergence detection


# ============================================================================
# Character Set & Label Encoding
# ============================================================================

class LabelEncoder:
    """Convert text labels to indices and vice versa"""
    
    def __init__(self):
        self.char2idx = {}
        self.idx2char = {}
        self.blank_idx = 0  # CTC blank token
        
    def build_vocab(self, texts):
        """Build character vocabulary from texts"""
        # Get all unique characters
        chars = set()
        for text in texts:
            chars.update(list(text))
        
        # Sort characters for consistent ordering
        chars = sorted(list(chars))
        
        # Create mappings (reserve 0 for CTC blank)
        self.char2idx = {char: idx + 1 for idx, char in enumerate(chars)}
        self.idx2char = {idx + 1: char for idx, char in enumerate(chars)}
        self.idx2char[0] = ''  # blank
        
        print(f"Vocabulary size: {len(self.char2idx)} characters")
        print(f"Characters: {sorted(self.char2idx.keys())}")
        
    def encode(self, text):
        """Convert text to indices"""
        return [self.char2idx.get(char, 0) for char in text]
    
    def decode(self, indices):
        """Convert indices to text"""
        chars = []
        for idx in indices:
            if idx != self.blank_idx and idx in self.idx2char:
                chars.append(self.idx2char[idx])
        return ''.join(chars)
    
    def decode_ctc(self, indices):
        """Decode CTC output (remove blanks and duplicates)"""
        chars = []
        prev_idx = None
        for idx in indices:
            if idx != self.blank_idx and idx != prev_idx:
                if idx in self.idx2char:
                    chars.append(self.idx2char[idx])
            prev_idx = idx
        return ''.join(chars)
    
    def num_classes(self):
        """Return number of classes (including blank)"""
        return len(self.char2idx) + 1


class AugmentationTransform:
    """Data augmentation for handwriting images"""
    
    def __init__(self, config):
        self.config = config
        self.rotation_degrees = config.AUG_ROTATION_DEGREES
        self.brightness = config.AUG_BRIGHTNESS
        self.contrast = config.AUG_CONTRAST
        self.blur_prob = config.AUG_BLUR_PROB
        self.noise_prob = config.AUG_NOISE_PROB
        self.elastic_prob = config.AUG_ELASTIC_PROB
    
    def elastic_transform(self, image, alpha=30, sigma=5):
        """Apply elastic deformation to image"""
        image_np = image if isinstance(image, np.ndarray) else np.array(image)
        shape = image_np.shape
        
        # Generate random displacement fields
        dx = gaussian_filter((np.random.rand(*shape) * 2 - 1), sigma) * alpha
        dy = gaussian_filter((np.random.rand(*shape) * 2 - 1), sigma) * alpha
        
        # Create coordinate mesh
        x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
        indices = (y + dy).reshape(-1), (x + dx).reshape(-1)
        
        # Apply transformation
        distorted = map_coordinates(image_np, indices, order=1, mode='reflect')
        return distorted.reshape(shape)
    
    def add_gaussian_noise(self, image, mean=0, std=0.02):
        """Add Gaussian noise to image"""
        image_np = image if isinstance(image, np.ndarray) else np.array(image)
        noise = np.random.normal(mean, std, image_np.shape)
        noisy = image_np + noise
        return np.clip(noisy, 0, 1).astype(np.float32)
    
    def __call__(self, image):
        """Apply random augmentations"""
        # Image should be numpy array [H, W] with values in [0, 1]
        
        # Random rotation
        if np.random.random() < 0.5:
            angle = np.random.uniform(-self.rotation_degrees, self.rotation_degrees)
            image_pil = TF.to_pil_image(image)
            image = np.array(TF.rotate(image_pil, angle, fill=1.0))  # Fill white
        
        # Random brightness
        if np.random.random() < 0.5:
            factor = 1 + np.random.uniform(-self.brightness, self.brightness)
            image = np.clip(image * factor, 0, 1)
        
        # Random contrast
        if np.random.random() < 0.5:
            factor = 1 + np.random.uniform(-self.contrast, self.contrast)
            mean = image.mean()
            image = np.clip((image - mean) * factor + mean, 0, 1)
        
        # Random Gaussian blur
        if np.random.random() < self.blur_prob:
            sigma = np.random.uniform(0.5, 1.5)
            image = gaussian_filter(image, sigma=sigma)
        
        # Random Gaussian noise
        if np.random.random() < self.noise_prob:
            image = self.add_gaussian_noise(image)
        
        # Elastic deformation (strong augmentation for handwriting)
        if np.random.random() < self.elastic_prob:
            image = self.elastic_transform(image, alpha=20, sigma=4)
        
        # Random affine (slight shearing/scaling)
        if np.random.random() < 0.3:
            # Convert to PIL for affine transform
            image_pil = TF.to_pil_image(image)
            # Random shear
            shear = np.random.uniform(-5, 5)
            image = np.array(TF.affine(image_pil, angle=0, translate=(0, 0), 
                                      scale=1.0, shear=shear, fill=1.0))
        
        # Ensure float32 and in range [0, 1]
        image = np.clip(image, 0, 1).astype(np.float32)
        
        return image


# ============================================================================
# Dataset
# ============================================================================

class WordDataset(Dataset):
    """Dataset for word images with text labels"""
    
    def __init__(self, df, images_path, label_encoder, transform=None, augmentation=None):
        self.df = df.reset_index(drop=True)
        self.images_path = Path(images_path)
        self.label_encoder = label_encoder
        self.transform = transform
        self.augmentation = augmentation  # For training augmentation
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        # Get filename and transcript
        row = self.df.iloc[idx]
        filename = row['filename']
        transcript = str(row['transcription'])
        
        # Extract basename from filename (handle full paths in CSV)
        # Normalize path separators (convert Windows \ to /)
        filename = filename.replace('\\', '/')
        filename = os.path.basename(filename)
        
        # Ensure .png extension
        if not filename.endswith('.png'):
            filename = f"{filename}.png"
        
        # Extract subdirectory structure from filename
        # Format: {form}-{writer}-{line}-{word}.png
        # Path: processed_word_dataset/{form}/{form}-{writer}/{filename}
        parts = filename.replace('.png', '').split('-')
        if len(parts) >= 2:
            form = parts[0]  # e.g., 'a01'
            writer = parts[1]  # e.g., '117'
            subdir = f"{form}/{form}-{writer}"
            img_path = self.images_path / subdir / filename
        else:
            # Fallback to direct path
            img_path = self.images_path / filename
        
        image = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        
        if image is None:
            # Return empty image if file not found
            image = np.zeros((Config.IMG_HEIGHT, 100), dtype=np.uint8)
        
        # Resize image - keep aspect ratio, fix height
        h, w = image.shape
        target_h = Config.IMG_HEIGHT
        target_w = int(w * target_h / h)
        
        # Ensure width is within bounds
        target_w = max(Config.MIN_WIDTH, min(target_w, Config.MAX_WIDTH))
        
        image = cv2.resize(image, (target_w, target_h))
        
        # Normalize to [0, 1]
        image = image.astype(np.float32) / 255.0
        
        # Apply augmentation (only for training)
        if self.augmentation is not None:
            image = self.augmentation(image)
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        else:
            # Convert to tensor
            image = torch.FloatTensor(image).unsqueeze(0)  # Add channel dimension
        
        # Encode label
        label = self.label_encoder.encode(transcript)
        label = torch.LongTensor(label)
        
        return image, label, transcript, target_w
    

def collate_fn(batch):
    """Custom collate function for variable length sequences and variable width images"""
    images, labels, transcripts, widths = zip(*batch)
    
    # Find max width in batch
    max_width = max(widths)
    batch_size = len(images)
    
    # Create padded tensor
    padded_images = torch.zeros(batch_size, 1, Config.IMG_HEIGHT, max_width)
    
    # Copy images into padded tensor
    for i, (img, w) in enumerate(zip(images, widths)):
        padded_images[i, :, :, :w] = img
    
    # Get lengths of labels
    label_lengths = torch.LongTensor([len(label) for label in labels])
    
    # Concatenate all labels
    labels = torch.cat(labels)
    
    # Get image widths for CTC
    img_widths = torch.LongTensor(widths)
    
    return padded_images, labels, label_lengths, transcripts, img_widths


# ============================================================================
# CRNN Model
# ============================================================================

class CRNN(nn.Module):
    """
    Convolutional Recurrent Neural Network for text recognition
    Architecture: CNN -> RNN -> Fully Connected
    """
    
    def __init__(self, img_height, num_chars, lstm_hidden=256, lstm_layers=2):
        super(CRNN, self).__init__()
        
        self.img_height = img_height
        self.num_chars = num_chars
        
        # Convolutional layers
        # Input: (batch, 1, 64, width)
        self.cnn = nn.Sequential(
            # Conv Layer 1
            nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 64xW -> 32xW/2
            
            # Conv Layer 2
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 32xW/2 -> 16xW/4
            
            # Conv Layer 3
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            
            # Conv Layer 4
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1)),  # 16xW/4 -> 8xW/4
            
            # Conv Layer 5
            nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            
            # Conv Layer 6
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1)),  # 8xW/4 -> 4xW/4
            
            # Conv Layer 7
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1)),  # 4xW/4 -> 2xW/4
            
            # Conv Layer 8
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True)  # 2xW/4
        )
        
        # Recurrent layers
        # After CNN: height will be 2, channels will be 512
        # So input size = 512 * 2 = 1024
        self.rnn = nn.LSTM(
            input_size=512 * 2,  # channels * remaining_height
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            bidirectional=True,
            batch_first=True
        )
        
        # Fully connected layer
        self.fc = nn.Linear(lstm_hidden * 2, num_chars)
        
    def forward(self, x):
        # CNN feature extraction
        conv = self.cnn(x)  # (batch, channels, height, width)
        
        # Reshape for RNN
        batch, channels, height, width = conv.size()
        
        # Flatten height into channels if height > 1
        if height > 1:
            conv = conv.view(batch, channels * height, width)  # (batch, channels*height, width)
        else:
            conv = conv.squeeze(2)  # (batch, channels, width)
        
        conv = conv.permute(0, 2, 1)  # (batch, width, channels)
        
        # RNN
        rnn_out, _ = self.rnn(conv)  # (batch, seq_len, hidden*2)
        
        # Fully connected
        output = self.fc(rnn_out)  # (batch, seq_len, num_chars)
        
        # Permute for CTC loss: (seq_len, batch, num_chars)
        output = output.permute(1, 0, 2)
        
        # Log softmax for CTC
        output = torch.nn.functional.log_softmax(output, dim=2)
        
        return output


# ============================================================================
# Training
# ============================================================================

class Trainer:
    """Trainer class for CRNN model"""
    
    def __init__(self, model, train_loader, val_loader, label_encoder, config):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.label_encoder = label_encoder
        self.config = config
        
        # Loss function (CTC Loss)
        self.criterion = nn.CTCLoss(blank=0, reduction='mean', zero_infinity=True)
        
        # Mixed precision training
        self.use_amp = config.USE_AMP
        self.scaler = torch.cuda.amp.GradScaler() if self.use_amp else None
        
        # Optimizer
        self.optimizer = optim.Adam(
            model.parameters(),
            lr=config.LEARNING_RATE,
            weight_decay=config.WEIGHT_DECAY
        )
        
        # Learning rate scheduler - optimized for large dataset
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=3,  # Reduced patience for larger dataset
            min_lr=1e-6  # Set minimum learning rate
        )
        
        # Training history
        self.train_losses = []
        self.val_losses = []
        self.val_accuracies = []
        self.char_accuracies = []  # Character-level accuracy
        self.learning_rates = []  # Track learning rate
        
        # For confusion matrix and detailed metrics
        self.all_predictions = []
        self.all_ground_truths = []
        
        # Early stopping
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        
        # Create checkpoint directory
        os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
        
    def train_epoch(self):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        
        progress_bar = tqdm(self.train_loader, desc='Training')
        
        for images, labels, label_lengths, transcripts, img_widths in progress_bar:
            # Move to device
            images = images.to(self.config.DEVICE)
            labels = labels.to(self.config.DEVICE)
            
            # Mixed precision forward pass
            with torch.cuda.amp.autocast(enabled=self.use_amp):
                # Forward pass
                outputs = self.model(images)  # (seq_len, batch, num_chars)
                
                # Calculate output lengths based on image widths
                # After CNN downsampling, the sequence length is approximately width/4
                output_lengths = (img_widths // 4).clamp(min=1)
                output_lengths = output_lengths.long()
                
                # Ensure output_lengths don't exceed actual output size
                output_lengths = torch.clamp(output_lengths, max=outputs.size(0))
                
                # Calculate loss
                loss = self.criterion(outputs, labels, output_lengths, label_lengths)
            
            # Backward pass with gradient scaling
            self.optimizer.zero_grad()
            if self.use_amp:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                self.optimizer.step()
            
            # Update progress bar
            total_loss += loss.item()
            progress_bar.set_postfix({'loss': loss.item()})
        
        avg_loss = total_loss / len(self.train_loader)
        return avg_loss
    
    def validate(self, collect_predictions=False):
        """Validate the model"""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        char_correct = 0
        char_total = 0
        
        predictions = []
        ground_truths = []
        
        with torch.no_grad():
            for images, labels, label_lengths, transcripts, img_widths in tqdm(self.val_loader, desc='Validation'):
                # Move to device
                images = images.to(self.config.DEVICE)
                labels = labels.to(self.config.DEVICE)
                
                # Forward pass
                outputs = self.model(images)
                
                # Calculate output lengths based on image widths
                output_lengths = (img_widths // 4).clamp(min=1).long()
                output_lengths = torch.clamp(output_lengths, max=outputs.size(0))
                
                # Calculate loss
                loss = self.criterion(outputs, labels, output_lengths, label_lengths)
                total_loss += loss.item()
                
                # Decode predictions
                _, preds = outputs.max(2)  # (seq_len, batch)
                preds = preds.transpose(0, 1)  # (batch, seq_len)
                
                # Calculate accuracy
                for pred, transcript in zip(preds, transcripts):
                    pred_text = self.label_encoder.decode_ctc(pred.cpu().numpy())
                    
                    # Word-level accuracy
                    if pred_text == transcript:
                        correct += 1
                    total += 1
                    
                    # Character-level accuracy
                    for i, (p, g) in enumerate(zip(pred_text.ljust(len(transcript)), transcript)):
                        if i < len(pred_text) and p == g:
                            char_correct += 1
                        char_total += 1
                    
                    if collect_predictions:
                        predictions.append(pred_text)
                        ground_truths.append(transcript)
        
        avg_loss = total_loss / len(self.val_loader)
        accuracy = correct / total if total > 0 else 0
        char_accuracy = char_correct / char_total if char_total > 0 else 0
        
        if collect_predictions:
            return avg_loss, accuracy, char_accuracy, predictions, ground_truths
        
        return avg_loss, accuracy, char_accuracy
    
    def train(self):
        """Full training loop"""
        print(f"Starting training on {self.config.DEVICE}")
        print(f"Training samples: {len(self.train_loader.dataset)}")
        print(f"Validation samples: {len(self.val_loader.dataset)}")
        print("=" * 60)
        
        for epoch in range(self.config.EPOCHS):
            print(f"\nEpoch {epoch + 1}/{self.config.EPOCHS}")
            print("-" * 60)
            
            # Train
            train_loss = self.train_epoch()
            self.train_losses.append(train_loss)
            
            # Validate
            val_loss, val_accuracy, char_accuracy = self.validate()
            self.val_losses.append(val_loss)
            self.val_accuracies.append(val_accuracy)
            self.char_accuracies.append(char_accuracy)
            
            # Track learning rate
            current_lr = self.optimizer.param_groups[0]['lr']
            self.learning_rates.append(current_lr)
            
            # Learning rate scheduling
            self.scheduler.step(val_loss)
            
            # Print metrics
            print(f"Train Loss: {train_loss:.4f}")
            print(f"Val Loss: {val_loss:.4f}")
            print(f"Val Accuracy: {val_accuracy:.4f} | Char Accuracy: {char_accuracy:.4f}")
            print(f"Learning Rate: {current_lr:.6f}")
            
            # Save best model
            if val_loss < self.best_val_loss - self.config.MIN_DELTA:
                self.best_val_loss = val_loss
                self.patience_counter = 0
                self.save_checkpoint('best')
                print(f"✓ Saved best model (val_loss: {val_loss:.4f})")
            else:
                self.patience_counter += 1
            
            # Save checkpoint every 10 epochs
            if (epoch + 1) % 10 == 0:
                self.save_checkpoint(f'epoch_{epoch + 1}')
            
            # Early stopping
            if self.patience_counter >= self.config.PATIENCE:
                print(f"\nEarly stopping triggered after {epoch + 1} epochs")
                break
        
        print("\n" + "=" * 60)
        print("Training completed!")
        print(f"Best validation loss: {self.best_val_loss:.4f}")
        
        # Collect predictions for final evaluation
        print("\nCollecting predictions for detailed analysis...")
        _, _, _, predictions, ground_truths = self.validate(collect_predictions=True)
        self.all_predictions = predictions
        self.all_ground_truths = ground_truths
        
        # Generate all visualizations
        self.plot_history()
        self.plot_detailed_metrics()
        self.plot_confusion_matrix()
        self.plot_sequence_length_analysis()
        self.generate_classification_report()
    
    def save_checkpoint(self, name):
        """Save model checkpoint"""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'val_accuracies': self.val_accuracies,
            'label_encoder': {
                'char2idx': self.label_encoder.char2idx,
                'idx2char': self.label_encoder.idx2char
            }
        }
        
        path = os.path.join(self.config.CHECKPOINT_DIR, f'{name}.pth')
        torch.save(checkpoint, path)
    
    def plot_history(self):
        """Plot training history"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        epochs = range(1, len(self.train_losses) + 1)
        
        # Plot losses
        ax1.plot(epochs, self.train_losses, label='Train Loss', linewidth=2)
        ax1.plot(epochs, self.val_losses, label='Val Loss', linewidth=2)
        ax1.set_xlabel('Epoch', fontsize=12)
        ax1.set_ylabel('Loss', fontsize=12)
        ax1.set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
        ax1.legend(fontsize=11)
        ax1.grid(True, alpha=0.3)
        
        # Plot word accuracy
        ax2.plot(epochs, self.val_accuracies, label='Word Accuracy', color='green', linewidth=2)
        ax2.plot(epochs, self.char_accuracies, label='Char Accuracy', color='orange', linewidth=2)
        ax2.set_xlabel('Epoch', fontsize=12)
        ax2.set_ylabel('Accuracy', fontsize=12)
        ax2.set_title('Validation Accuracy (Word & Character)', fontsize=14, fontweight='bold')
        ax2.legend(fontsize=11)
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim([0, 1])
        
        # Plot learning rate
        ax3.plot(epochs, self.learning_rates, color='red', linewidth=2)
        ax3.set_xlabel('Epoch', fontsize=12)
        ax3.set_ylabel('Learning Rate', fontsize=12)
        ax3.set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
        ax3.set_yscale('log')
        ax3.grid(True, alpha=0.3)
        
        # Plot loss difference (overfitting indicator)
        loss_diff = [train - val for train, val in zip(self.train_losses, self.val_losses)]
        ax4.plot(epochs, loss_diff, color='purple', linewidth=2)
        ax4.axhline(y=0, color='black', linestyle='--', alpha=0.5)
        ax4.set_xlabel('Epoch', fontsize=12)
        ax4.set_ylabel('Train Loss - Val Loss', fontsize=12)
        ax4.set_title('Overfitting Indicator', fontsize=14, fontweight='bold')
        ax4.grid(True, alpha=0.3)
        ax4.fill_between(epochs, 0, loss_diff, where=[d > 0 for d in loss_diff], 
                         color='red', alpha=0.3, label='Overfitting')
        ax4.fill_between(epochs, 0, loss_diff, where=[d <= 0 for d in loss_diff], 
                         color='green', alpha=0.3, label='Good Generalization')
        ax4.legend(fontsize=10)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.config.CHECKPOINT_DIR, 'training_history.png'), dpi=300)
        print(f"✓ Training history plot saved")
        plt.close()


    def plot_detailed_metrics(self):
        """Plot detailed performance metrics"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        # Calculate edit distances
        from difflib import SequenceMatcher
        similarities = []
        edit_distances = []
        for pred, gt in zip(self.all_predictions, self.all_ground_truths):
            sim = SequenceMatcher(None, pred, gt).ratio()
            similarities.append(sim)
            # Simple edit distance
            if len(pred) == 0 and len(gt) == 0:
                edit_distances.append(0)
            else:
                edit_distances.append(1 - sim)
        
        # Plot similarity distribution
        ax1.hist(similarities, bins=50, edgecolor='black', alpha=0.7, color='skyblue')
        ax1.set_xlabel('Similarity Score', fontsize=12)
        ax1.set_ylabel('Frequency', fontsize=12)
        ax1.set_title('Prediction Similarity Distribution', fontsize=14, fontweight='bold')
        ax1.axvline(x=np.mean(similarities), color='red', linestyle='--', 
                   label=f'Mean: {np.mean(similarities):.3f}', linewidth=2)
        ax1.legend(fontsize=11)
        ax1.grid(True, alpha=0.3)
        
        # Plot length comparison
        pred_lengths = [len(p) for p in self.all_predictions]
        gt_lengths = [len(g) for g in self.all_ground_truths]
        ax2.scatter(gt_lengths, pred_lengths, alpha=0.3, s=10)
        max_len = max(max(pred_lengths), max(gt_lengths))
        ax2.plot([0, max_len], [0, max_len], 'r--', label='Perfect Prediction', linewidth=2)
        ax2.set_xlabel('Ground Truth Length', fontsize=12)
        ax2.set_ylabel('Predicted Length', fontsize=12)
        ax2.set_title('Sequence Length Comparison', fontsize=14, fontweight='bold')
        ax2.legend(fontsize=11)
        ax2.grid(True, alpha=0.3)
        
        # Plot accuracy by length
        length_acc = {}
        for pred, gt in zip(self.all_predictions, self.all_ground_truths):
            length = len(gt)
            if length not in length_acc:
                length_acc[length] = {'correct': 0, 'total': 0}
            length_acc[length]['total'] += 1
            if pred == gt:
                length_acc[length]['correct'] += 1
        
        lengths = sorted(length_acc.keys())
        accuracies = [length_acc[l]['correct'] / length_acc[l]['total'] for l in lengths]
        counts = [length_acc[l]['total'] for l in lengths]
        
        ax3.scatter(lengths, accuracies, s=[c/10 for c in counts], alpha=0.6)
        ax3.set_xlabel('Sequence Length', fontsize=12)
        ax3.set_ylabel('Accuracy', fontsize=12)
        ax3.set_title('Accuracy by Sequence Length', fontsize=14, fontweight='bold')
        ax3.grid(True, alpha=0.3)
        ax3.set_ylim([0, 1])
        
        # Plot error analysis
        correct = sum([1 for p, g in zip(self.all_predictions, self.all_ground_truths) if p == g])
        incorrect = len(self.all_predictions) - correct
        
        categories = ['Correct', 'Incorrect']
        values = [correct, incorrect]
        colors = ['green', 'red']
        ax4.bar(categories, values, color=colors, alpha=0.7, edgecolor='black')
        ax4.set_ylabel('Count', fontsize=12)
        ax4.set_title(f'Overall Performance (Acc: {correct/len(self.all_predictions):.2%})', 
                     fontsize=14, fontweight='bold')
        ax4.grid(True, alpha=0.3, axis='y')
        
        # Add count labels on bars
        for i, (cat, val) in enumerate(zip(categories, values)):
            ax4.text(i, val, str(val), ha='center', va='bottom', fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.config.CHECKPOINT_DIR, 'detailed_metrics.png'), dpi=300)
        print(f"✓ Detailed metrics plot saved")
        plt.close()
    
    def plot_confusion_matrix(self):
        """Plot character-level confusion matrix"""
        # Get all characters
        all_chars = set()
        char_predictions = []
        char_ground_truths = []
        
        for pred, gt in zip(self.all_predictions, self.all_ground_truths):
            all_chars.update(pred)
            all_chars.update(gt)
            # Align sequences for character-level comparison
            max_len = max(len(pred), len(gt))
            pred_padded = pred.ljust(max_len, ' ')
            gt_padded = gt.ljust(max_len, ' ')
            char_predictions.extend(list(pred_padded))
            char_ground_truths.extend(list(gt_padded))
        
        # Limit to top 30 most common characters for readability
        from collections import Counter
        char_freq = Counter(char_ground_truths)
        top_chars = [char for char, _ in char_freq.most_common(30)]
        
        # Filter predictions and ground truths
        filtered_preds = []
        filtered_gts = []
        for p, g in zip(char_predictions, char_ground_truths):
            if g in top_chars:
                filtered_preds.append(p if p in top_chars else 'OTHER')
                filtered_gts.append(g)
        
        # Create confusion matrix
        labels = top_chars + ['OTHER'] if 'OTHER' in filtered_preds else top_chars
        cm = confusion_matrix(filtered_gts, filtered_preds, labels=labels)
        
        # Normalize
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        cm_normalized = np.nan_to_num(cm_normalized)
        
        # Plot
        fig, ax = plt.subplots(figsize=(16, 14))
        sns.heatmap(cm_normalized, annot=False, fmt='.2f', cmap='Blues', 
                   xticklabels=labels, yticklabels=labels, ax=ax, cbar_kws={'label': 'Normalized Frequency'})
        ax.set_xlabel('Predicted Character', fontsize=14)
        ax.set_ylabel('True Character', fontsize=14)
        ax.set_title('Character-Level Confusion Matrix (Top 30 Characters)', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(self.config.CHECKPOINT_DIR, 'confusion_matrix.png'), dpi=300)
        print(f"✓ Confusion matrix saved")
        plt.close()
    
    def plot_sequence_length_analysis(self):
        """Analyze performance by sequence characteristics"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        # Ground truth length distribution
        gt_lengths = [len(g) for g in self.all_ground_truths]
        ax1.hist(gt_lengths, bins=30, edgecolor='black', alpha=0.7, color='lightgreen')
        ax1.set_xlabel('Sequence Length', fontsize=12)
        ax1.set_ylabel('Frequency', fontsize=12)
        ax1.set_title('Ground Truth Length Distribution', fontsize=14, fontweight='bold')
        ax1.axvline(x=np.mean(gt_lengths), color='red', linestyle='--', 
                   label=f'Mean: {np.mean(gt_lengths):.1f}', linewidth=2)
        ax1.legend(fontsize=11)
        ax1.grid(True, alpha=0.3)
        
        # Prediction errors by length
        length_errors = {}
        for pred, gt in zip(self.all_predictions, self.all_ground_truths):
            length = len(gt)
            if length not in length_errors:
                length_errors[length] = []
            length_errors[length].append(abs(len(pred) - len(gt)))
        
        lengths = sorted(length_errors.keys())
        avg_errors = [np.mean(length_errors[l]) for l in lengths]
        ax2.scatter(lengths, avg_errors, s=50, alpha=0.6)
        ax2.set_xlabel('Ground Truth Length', fontsize=12)
        ax2.set_ylabel('Avg Length Error', fontsize=12)
        ax2.set_title('Average Length Prediction Error', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        # Character frequency analysis
        from collections import Counter
        all_chars = ''.join(self.all_ground_truths)
        char_freq = Counter(all_chars)
        top_20 = char_freq.most_common(20)
        chars, freqs = zip(*top_20)
        
        ax3.barh(range(len(chars)), freqs, color='coral', alpha=0.7, edgecolor='black')
        ax3.set_yticks(range(len(chars)))
        ax3.set_yticklabels([repr(c) for c in chars])
        ax3.set_xlabel('Frequency', fontsize=12)
        ax3.set_title('Top 20 Character Frequencies', fontsize=14, fontweight='bold')
        ax3.grid(True, alpha=0.3, axis='x')
        
        # Per-character accuracy
        char_accuracy = {}
        for pred, gt in zip(self.all_predictions, self.all_ground_truths):
            for i, gt_char in enumerate(gt):
                if gt_char not in char_accuracy:
                    char_accuracy[gt_char] = {'correct': 0, 'total': 0}
                char_accuracy[gt_char]['total'] += 1
                if i < len(pred) and pred[i] == gt_char:
                    char_accuracy[gt_char]['correct'] += 1
        
        # Get accuracy for top 20 chars
        top_char_acc = [(c, char_accuracy[c]['correct'] / char_accuracy[c]['total']) 
                        for c, _ in top_20 if c in char_accuracy]
        if top_char_acc:
            chars_acc, accs = zip(*top_char_acc)
            ax4.barh(range(len(chars_acc)), accs, color='lightblue', alpha=0.7, edgecolor='black')
            ax4.set_yticks(range(len(chars_acc)))
            ax4.set_yticklabels([repr(c) for c in chars_acc])
            ax4.set_xlabel('Accuracy', fontsize=12)
            ax4.set_title('Per-Character Accuracy (Top 20)', fontsize=14, fontweight='bold')
            ax4.set_xlim([0, 1])
            ax4.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.config.CHECKPOINT_DIR, 'sequence_analysis.png'), dpi=300)
        print(f"✓ Sequence analysis plot saved")
        plt.close()
    
    def generate_classification_report(self):
        """Generate and save detailed classification report"""
        report_path = os.path.join(self.config.CHECKPOINT_DIR, 'evaluation_report.txt')
        
        with open(report_path, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("CRNN MODEL EVALUATION REPORT\n")
            f.write("=" * 80 + "\n\n")
            
            # Overall metrics
            word_accuracy = sum([1 for p, g in zip(self.all_predictions, self.all_ground_truths) if p == g]) / len(self.all_predictions)
            f.write(f"Total Samples: {len(self.all_predictions)}\n")
            f.write(f"Word-Level Accuracy: {word_accuracy:.4f} ({word_accuracy*100:.2f}%)\n\n")
            
            # Character-level metrics
            char_correct = 0
            char_total = 0
            for pred, gt in zip(self.all_predictions, self.all_ground_truths):
                for i in range(max(len(pred), len(gt))):
                    pred_char = pred[i] if i < len(pred) else ''
                    gt_char = gt[i] if i < len(gt) else ''
                    if pred_char == gt_char and gt_char != '':
                        char_correct += 1
                    if gt_char != '':
                        char_total += 1
            
            char_accuracy = char_correct / char_total if char_total > 0 else 0
            f.write(f"Character-Level Accuracy: {char_accuracy:.4f} ({char_accuracy*100:.2f}%)\n")
            f.write(f"Total Characters: {char_total}\n\n")
            
            # Sequence length statistics
            from difflib import SequenceMatcher
            gt_lengths = [len(g) for g in self.all_ground_truths]
            pred_lengths = [len(p) for p in self.all_predictions]
            similarities = [SequenceMatcher(None, p, g).ratio() for p, g in zip(self.all_predictions, self.all_ground_truths)]
            
            f.write("Sequence Length Statistics:\n")
            f.write(f"  Ground Truth - Mean: {np.mean(gt_lengths):.2f}, Median: {np.median(gt_lengths):.0f}, Std: {np.std(gt_lengths):.2f}\n")
            f.write(f"  Predictions  - Mean: {np.mean(pred_lengths):.2f}, Median: {np.median(pred_lengths):.0f}, Std: {np.std(pred_lengths):.2f}\n\n")
            
            f.write("Similarity Statistics:\n")
            f.write(f"  Mean: {np.mean(similarities):.4f}\n")
            f.write(f"  Median: {np.median(similarities):.4f}\n")
            f.write(f"  Std: {np.std(similarities):.4f}\n\n")
            
            # Training summary
            f.write("Training Summary:\n")
            f.write(f"  Final Train Loss: {self.train_losses[-1]:.4f}\n")
            f.write(f"  Final Val Loss: {self.val_losses[-1]:.4f}\n")
            f.write(f"  Best Val Loss: {self.best_val_loss:.4f}\n")
            f.write(f"  Total Epochs: {len(self.train_losses)}\n")
            f.write(f"  Final Learning Rate: {self.learning_rates[-1]:.6f}\n\n")
            
            # Sample errors
            f.write("Sample Errors (First 20):\n")
            f.write("-" * 80 + "\n")
            error_count = 0
            for pred, gt in zip(self.all_predictions, self.all_ground_truths):
                if pred != gt and error_count < 20:
                    f.write(f"Ground Truth: '{gt}'\n")
                    f.write(f"Predicted:    '{pred}'\n")
                    sim = SequenceMatcher(None, pred, gt).ratio()
                    f.write(f"Similarity:   {sim:.3f}\n")
                    f.write("-" * 80 + "\n")
                    error_count += 1
            
            f.write("\n" + "=" * 80 + "\n")
            f.write("END OF REPORT\n")
            f.write("=" * 80 + "\n")
        
        print(f"✓ Evaluation report saved to {report_path}")
        print(f"  Word Accuracy: {word_accuracy:.4f}")
        print(f"  Character Accuracy: {char_accuracy:.4f}")


# ============================================================================
# Inference
# ============================================================================

def predict(model, image_path, label_encoder, device):
    """Predict text from an image"""
    model.eval()
    
    # Load and preprocess image
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None
    
    # Resize maintaining aspect ratio with fixed height
    h, w = image.shape
    target_h = Config.IMG_HEIGHT
    target_w = int(w * target_h / h)
    target_w = max(Config.MIN_WIDTH, min(target_w, Config.MAX_WIDTH))
    
    image = cv2.resize(image, (target_w, target_h))
    image = image.astype(np.float32) / 255.0
    image = torch.FloatTensor(image).unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
    image = image.to(device)
    
    # Predict
    with torch.no_grad():
        output = model(image)
        _, pred = output.max(2)
        pred = pred.transpose(0, 1).squeeze(0)
        pred_text = label_encoder.decode_ctc(pred.cpu().numpy())
    
    return pred_text


def test_samples(model, test_loader, label_encoder, device, num_samples=10):
    """Test on sample images and display results"""
    model.eval()
    
    print("\n" + "=" * 60)
    print("Sample Predictions:")
    print("=" * 60)
    
    samples_shown = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels, label_lengths, transcripts, img_widths in test_loader:
            if samples_shown >= num_samples:
                break
            
            images = images.to(device)
            
            # Predict
            outputs = model(images)
            _, preds = outputs.max(2)
            preds = preds.transpose(0, 1)
            
            # Show predictions
            for pred, transcript in zip(preds, transcripts):
                pred_text = label_encoder.decode_ctc(pred.cpu().numpy())
                
                if samples_shown < num_samples:
                    print(f"Ground Truth: '{transcript}'")
                    print(f"Predicted:    '{pred_text}'")
                    print(f"Match: {'✓' if pred_text == transcript else '✗'}")
                    print("-" * 60)
                    samples_shown += 1
                
                if pred_text == transcript:
                    correct += 1
                total += 1
                
                if samples_shown >= num_samples:
                    break
    
    accuracy = correct / total if total > 0 else 0
    print(f"\nAccuracy on {total} samples: {accuracy:.4f}")


# ============================================================================
# Main
# ============================================================================

def main():
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    print("=" * 60)
    print("CRNN Training for Word Recognition")
    print("=" * 60)
    print(f"Device: {Config.DEVICE}")
    print(f"Dataset Size: 102,036 images")
    print(f"Batch Size: {Config.BATCH_SIZE}")
    print(f"Num Workers: {Config.NUM_WORKERS}")
    if Config.USE_GPU:
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        # Enable TF32 for faster training on RTX 3070 Ti
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print("TF32 enabled for faster training")
    
    # Load labels
    print("\nLoading dataset...")
    df = pd.read_csv(Config.LABELS_CSV)
    print(f"Total samples: {len(df)}")
    
    # Filter out empty transcripts
    df = df[df['transcription'].notna()]
    df = df[df['transcription'].str.strip() != '']
    print(f"Valid samples: {len(df)}")
    
    # Validate image files exist
    print("\nValidating image files...")
    valid_indices = []
    images_path = Path(Config.IMAGES_PATH)
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Checking images"):
        filename = row['filename']
        filename = filename.replace('\\', '/')
        filename = os.path.basename(filename)
        if not filename.endswith('.png'):
            filename = f"{filename}.png"
        
        parts = filename.replace('.png', '').split('-')
        if len(parts) >= 2:
            form = parts[0]
            writer = parts[1]
            subdir = f"{form}/{form}-{writer}"
            img_path = images_path / subdir / filename
        else:
            img_path = images_path / filename
        
        if img_path.exists():
            valid_indices.append(idx)
    
    df = df.loc[valid_indices].reset_index(drop=True)
    print(f"Valid image files: {len(df)} (removed {len(valid_indices) - len(df)} missing)")
    
    # Build vocabulary
    print("\nBuilding vocabulary...")
    label_encoder = LabelEncoder()
    label_encoder.build_vocab(df['transcription'].values)
    
    # Split dataset
    print("\nSplitting dataset...")
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # Shuffle
    
    train_size = int(len(df) * Config.TRAIN_SPLIT)
    val_size = int(len(df) * Config.VAL_SPLIT)
    
    train_df = df[:train_size]
    val_df = df[train_size:train_size + val_size]
    test_df = df[train_size + val_size:]
    
    print(f"Train: {len(train_df)} samples")
    print(f"Val: {len(val_df)} samples")
    print(f"Test: {len(test_df)} samples")
    
    # Create augmentation transform (only for training)
    augmentation = None
    if Config.USE_AUGMENTATION:
        augmentation = AugmentationTransform(Config)
        print(f"\nData Augmentation Enabled:")
        print(f"  - Rotation: ±{Config.AUG_ROTATION_DEGREES}°")
        print(f"  - Brightness: ±{Config.AUG_BRIGHTNESS*100}%")
        print(f"  - Contrast: ±{Config.AUG_CONTRAST*100}%")
        print(f"  - Blur probability: {Config.AUG_BLUR_PROB*100}%")
        print(f"  - Noise probability: {Config.AUG_NOISE_PROB*100}%")
        print(f"  - Elastic deformation: {Config.AUG_ELASTIC_PROB*100}%")
        print(f"  - Effective training samples: ~{len(train_df)} (augmented on-the-fly)")
    
    # Create datasets
    train_dataset = WordDataset(train_df, Config.IMAGES_PATH, label_encoder, augmentation=augmentation)
    val_dataset = WordDataset(val_df, Config.IMAGES_PATH, label_encoder, augmentation=None)
    test_dataset = WordDataset(test_df, Config.IMAGES_PATH, label_encoder, augmentation=None)
    
    # Create data loaders - optimized for RTX 3070 Ti
    train_loader = DataLoader(
        train_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=True,
        num_workers=Config.NUM_WORKERS,
        collate_fn=collate_fn,
        pin_memory=Config.PIN_MEMORY,
        prefetch_factor=Config.PREFETCH_FACTOR,
        persistent_workers=True  # Keep workers alive between epochs
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        num_workers=Config.NUM_WORKERS,
        collate_fn=collate_fn,
        pin_memory=Config.PIN_MEMORY,
        prefetch_factor=Config.PREFETCH_FACTOR,
        persistent_workers=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        num_workers=Config.NUM_WORKERS,
        collate_fn=collate_fn,
        pin_memory=Config.PIN_MEMORY,
        prefetch_factor=Config.PREFETCH_FACTOR,
        persistent_workers=True
    )
    
    # Create model
    print("\nCreating CRNN model...")
    model = CRNN(
        img_height=Config.IMG_HEIGHT,
        num_chars=label_encoder.num_classes(),
        lstm_hidden=Config.LSTM_HIDDEN_SIZE,
        lstm_layers=Config.NUM_LSTM_LAYERS
    )
    model = model.to(Config.DEVICE)
    
    # Print model summary
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Train
    trainer = Trainer(model, train_loader, val_loader, label_encoder, Config)
    trainer.train()
    
    # Test on samples
    print("\n" + "=" * 60)
    print("Testing on sample images...")
    test_samples(model, test_loader, label_encoder, Config.DEVICE, num_samples=20)
    
    print("\n" + "=" * 60)
    print("Training complete!")
    print(f"Best model saved to: {Config.BEST_MODEL_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()
