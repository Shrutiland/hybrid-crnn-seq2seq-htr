import os
import pandas as pd
import numpy as np
from pathlib import Path
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, datasets
from torch.utils.data import random_split
import torch.nn.functional as F
from tqdm import tqdm
import matplotlib.pyplot as plt
import Levenshtein
from collections import defaultdict
import json
from sklearn.metrics import confusion_matrix
import seaborn as sns

DATA_DIR = os.environ.get("HTR_DATA_DIR", "./data")

class Config:
    DATASET_PATH = DATA_DIR
    CHAR_DATASET_PATH = os.path.join(DATA_DIR, "dataset")
    WORD_IMAGES_PATH = os.path.join(DATA_DIR, "processed_word_dataset")
    WORD_LABELS_CSV = os.path.join(DATA_DIR, "words.csv")
    
    CHECKPOINT_DIR = os.path.join(DATA_DIR, "checkpoints")
    CNN_CHECKPOINT = os.path.join(DATA_DIR, "checkpoints/pretrained_cnn.pth")
    FINAL_MODEL_PATH = os.path.join(DATA_DIR, "checkpoints/final_crnn_model.pth")
    
    STAGE1_BATCH_SIZE = 128
    STAGE1_EPOCHS = 20
    STAGE1_LR = 0.001
    STAGE1_IMG_SIZE = 64
    
    STAGE2_BATCH_SIZE = 32
    STAGE2_EPOCHS = 50
    STAGE2_LR = 0.0003
    STAGE2_IMG_HEIGHT = 64
    STAGE2_MAX_WIDTH = 512
    STAGE2_MIN_WIDTH = 32
    
    FREEZE_CNN_INITIALLY = False  # Train end-to-end from start for better adaptation
    UNFREEZE_AFTER_EPOCHS = 10  # Not used if FREEZE_CNN_INITIALLY = False
    
    WEIGHT_DECAY = 1e-5
    TRAIN_SPLIT = 0.7
    VAL_SPLIT = 0.15
    TEST_SPLIT = 0.15
    
    NUM_LSTM_LAYERS = 2  # Matching word-only model for fair comparison
    LSTM_HIDDEN_SIZE = 256
    
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    USE_GPU = torch.cuda.is_available()
    NUM_WORKERS = 6 if USE_GPU else 4
    PIN_MEMORY = True if USE_GPU else False
    USE_AMP = USE_GPU
    
    # Output directories
    CHECKPOINT_DIR = os.path.join(DATA_DIR, "checkpoints")
    PLOTS_DIR = os.path.join(DATA_DIR, "plots")
    METRICS_DIR = os.path.join(DATA_DIR, "metrics")

# Utility functions for metrics and plotting
def calculate_cer(prediction, target):
    """Calculate Character Error Rate"""
    if len(target) == 0:
        return 0.0 if len(prediction) == 0 else 1.0
    distance = Levenshtein.distance(prediction, target)
    return distance / len(target)

def calculate_wer(prediction, target):
    """Calculate Word Error Rate"""
    pred_words = prediction.split()
    target_words = target.split()
    
    if len(target_words) == 0:
        return 0.0 if len(pred_words) == 0 else 1.0
    
    distance = Levenshtein.distance(' '.join(pred_words), ' '.join(target_words))
    return distance / len(' '.join(target_words))

def plot_training_curves(metrics_dict, save_path, title="Training Curves"):
    """Plot and save training curves"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle(title, fontsize=16)
    
    # Loss curves
    if 'train_loss' in metrics_dict and 'val_loss' in metrics_dict:
        axes[0, 0].plot(metrics_dict['train_loss'], label='Train Loss', marker='o')
        axes[0, 0].plot(metrics_dict['val_loss'], label='Val Loss', marker='s')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Loss Curves')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
    
    # Accuracy curves (for Stage 1)
    if 'train_acc' in metrics_dict and 'val_acc' in metrics_dict:
        axes[0, 1].plot(metrics_dict['train_acc'], label='Train Accuracy', marker='o')
        axes[0, 1].plot(metrics_dict['val_acc'], label='Val Accuracy', marker='s')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy (%)')
        axes[0, 1].set_title('Accuracy Curves')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
    
    # CER curves (for Stage 2)
    if 'train_cer' in metrics_dict and 'val_cer' in metrics_dict:
        axes[1, 0].plot(metrics_dict['train_cer'], label='Train CER', marker='o', color='orange')
        axes[1, 0].plot(metrics_dict['val_cer'], label='Val CER', marker='s', color='red')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('CER')
        axes[1, 0].set_title('Character Error Rate')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
    
    # WER curves (for Stage 2)
    if 'train_wer' in metrics_dict and 'val_wer' in metrics_dict:
        axes[1, 1].plot(metrics_dict['train_wer'], label='Train WER', marker='o', color='green')
        axes[1, 1].plot(metrics_dict['val_wer'], label='Val WER', marker='s', color='blue')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('WER')
        axes[1, 1].set_title('Word Error Rate')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
    
    # Exact match accuracy for Stage 2
    if 'val_exact_match' in metrics_dict:
        axes[0, 1].clear()
        axes[0, 1].plot(metrics_dict['val_exact_match'], label='Val Exact Match', marker='s', color='purple')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Exact Match Accuracy (%)')
        axes[0, 1].set_title('Exact Match Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"📊 Saved training curves to {save_path}")

def save_metrics_json(metrics_dict, save_path):
    """Save metrics to JSON file"""
    with open(save_path, 'w') as f:
        json.dump(metrics_dict, f, indent=4)
    print(f"💾 Saved metrics to {save_path}")

def plot_confusion_matrix(y_true, y_pred, class_names, save_path, title="Confusion Matrix"):
    """Plot and save confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    
    # Calculate percentages
    cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    
    # For large number of classes, create a more compact visualization
    if len(class_names) > 20:
        plt.figure(figsize=(20, 18))
        sns.heatmap(cm_percent, annot=False, fmt='.1f', cmap='Blues', 
                    xticklabels=class_names, yticklabels=class_names,
                    cbar_kws={'label': 'Percentage (%)'})
    else:
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm_percent, annot=True, fmt='.1f', cmap='Blues', 
                    xticklabels=class_names, yticklabels=class_names,
                    cbar_kws={'label': 'Percentage (%)'})
    
    plt.title(title, fontsize=16, pad=20)
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"📊 Saved confusion matrix to {save_path}")

def plot_character_confusion_matrix(char_confusions, top_n=30, save_path=None, title="Top Character Confusions"):
    """Plot character-level confusion matrix for sequence recognition"""
    if not char_confusions:
        print("No character confusions to plot")
        return
    
    # Get top N most confused character pairs
    sorted_confusions = sorted(char_confusions.items(), key=lambda x: x[1], reverse=True)[:top_n]
    
    if not sorted_confusions:
        print("No character confusions found")
        return
    
    labels = [f"'{true}' → '{pred}'" for (true, pred), _ in sorted_confusions]
    counts = [count for _, count in sorted_confusions]
    
    plt.figure(figsize=(14, 8))
    bars = plt.barh(range(len(labels)), counts, color='coral')
    plt.yticks(range(len(labels)), labels, fontsize=9)
    plt.xlabel('Error Count', fontsize=12)
    plt.title(title, fontsize=14, pad=15)
    plt.gca().invert_yaxis()
    
    # Add count labels on bars
    for i, (bar, count) in enumerate(zip(bars, counts)):
        plt.text(count + max(counts)*0.01, i, str(count), 
                va='center', fontsize=8, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"📊 Saved character confusion matrix to {save_path}")

class CharacterCNN(nn.Module):
    def __init__(self, num_classes):
        super(CharacterCNN, self).__init__()
        
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout_conv = nn.Dropout2d(0.2)
        
        self.fc1 = nn.Linear(256 * 4 * 4, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, num_classes)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.dropout_conv(x)
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.dropout_conv(x)
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = self.pool(F.relu(self.bn4(self.conv4(x))))
        
        x = x.view(x.size(0), -1)
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.dropout(F.relu(self.fc2(x)))
        x = self.fc3(x)
        return x

class CRNN_WithPretrainedCNN(nn.Module):
    def __init__(self, pretrained_cnn, num_chars, img_height=64, lstm_hidden=256, lstm_layers=2):
        super(CRNN_WithPretrainedCNN, self).__init__()
        
        self.img_height = img_height
        self.num_chars = num_chars
        
        print("\n🔄 Building improved CRNN with pretrained CNN weights...")
        
        # Block 1: Start with pretrained CNN layer 1, expand to match word-only model
        # 1 → 64 (word-only uses 64, pretrained has 32)
        # Initialize conv1a with pretrained weights, add conv1b
        self.conv1a = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv1a.load_state_dict(pretrained_cnn.conv1.state_dict())
        self.conv1b = nn.Conv2d(32, 64, kernel_size=3, padding=1)  # Expand to 64
        self.bn1 = nn.BatchNorm2d(64)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)  # 64 → 32 height, W → W/2
        self.residual1 = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm2d(64)
        )
        
        # Block 2: Use pretrained conv2, add second layer
        # 64 → 128
        self.conv2a = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        # Initialize first 32 channels from pretrained conv2
        with torch.no_grad():
            self.conv2a.weight[:32, :32, :, :] = pretrained_cnn.conv2.weight[:32, :32, :, :]
            self.conv2a.bias[:32] = pretrained_cnn.conv2.bias[:32]
        self.conv2b = nn.Conv2d(64, 128, kernel_size=3, padding=1)  # Expand to 128
        self.bn2 = nn.BatchNorm2d(128)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)  # 32 → 16 height, W/2 → W/4
        self.residual2 = nn.Conv2d(64, 128, kernel_size=1, stride=1)
        
        # Block 3: Use pretrained conv3, add second layer  
        # 128 → 256
        self.conv3a = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        # Initialize first 64 channels from pretrained conv3
        with torch.no_grad():
            self.conv3a.weight[:64, :64, :, :] = pretrained_cnn.conv3.weight[:64, :64, :, :]
            self.conv3a.bias[:64] = pretrained_cnn.conv3.bias[:64]
        self.conv3b = nn.Conv2d(128, 256, kernel_size=3, padding=1)  # Expand to 256
        self.bn3 = nn.BatchNorm2d(256)
        self.pool3 = nn.MaxPool2d(kernel_size=(2, 1))  # 16 → 8 height, W/4 stays W/4
        self.residual3 = nn.Conv2d(128, 256, kernel_size=1, stride=1)
        
        self.dropout_conv = nn.Dropout2d(0.2)
        
        # After pooling: height = 8, width = W/4, channels = 256
        # Much better than previous W/16!
        cnn_output_height = 8  # 64 / 2 / 2 / 2 = 8
        cnn_output_channels = 256
        
        print(f"✅ CNN output: {cnn_output_channels} channels × {cnn_output_height} height = {cnn_output_channels * cnn_output_height} features per timestep")
        print(f"✅ Sequence length: W/4 (4x better than previous W/16)")
        
        self.rnn = nn.LSTM(
            input_size=cnn_output_channels * cnn_output_height,  # 2048, matching word-only model
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            bidirectional=True,
            batch_first=True
        )
        
        self.fc = nn.Linear(lstm_hidden * 2, num_chars)
    
    def freeze_cnn(self):
        """Freeze only the pretrained conv layers (not batch norms or new layers)"""
        print("🔒 Freezing pretrained CNN layers...")
        for param in [self.conv1a, self.conv2a, self.conv3a]:
            for p in param.parameters():
                p.requires_grad = False
        print("✅ Pretrained CNN layers frozen (new layers remain trainable)")
    
    def unfreeze_cnn(self):
        """Unfreeze all CNN layers for fine-tuning"""
        print("🔓 Unfreezing all CNN layers for fine-tuning...")
        for param in [self.conv1a, self.conv1b, self.bn1, 
                      self.conv2a, self.conv2b, self.bn2,
                      self.conv3a, self.conv3b, self.bn3]:
            for p in param.parameters():
                p.requires_grad = True
        print("✅ All CNN layers unfrozen")
    
    def forward(self, x):
        # Block 1 with residual connection (matches word-only architecture)
        identity = self.residual1(x)
        out = F.relu(self.conv1a(x))
        out = F.relu(self.conv1b(out))
        out = self.bn1(out)
        out += identity  # Add skip connection
        out = F.relu(out)
        out = self.pool1(out)  # (batch, 64, 32, W/2)
        
        # Block 2 with residual connection
        identity = self.residual2(out)
        out = F.relu(self.conv2a(out))
        out = F.relu(self.conv2b(out))
        out = self.bn2(out)
        out += identity  # Add skip connection
        out = F.relu(out)
        out = self.pool2(out)  # (batch, 128, 16, W/4)
        
        # Block 3 with residual connection
        identity = self.residual3(out)
        out = F.relu(self.conv3a(out))
        out = F.relu(self.conv3b(out))
        out = self.bn3(out)
        out += identity  # Add skip connection
        out = F.relu(out)
        conv = self.pool3(out)  # (batch, 256, 8, W/4)
        
        # Reshape for RNN (same as word-only model)
        batch, channels, height, width = conv.size()
        conv = conv.view(batch, channels * height, width)  # (batch, 2048, W/4)
        conv = conv.permute(0, 2, 1)  # (batch, W/4, 2048)
        
        # RNN and output
        rnn_out, _ = self.rnn(conv)  # (batch, W/4, 512)
        output = self.fc(rnn_out)  # (batch, W/4, num_chars)
        output = output.permute(1, 0, 2)  # (W/4, batch, num_chars) for CTC
        output = F.log_softmax(output, dim=2)
        
        return output

class LabelEncoder:
    def __init__(self):
        self.char2idx = {}
        self.idx2char = {}
        self.blank_idx = 0
        
    def build_vocab(self, texts):
        chars = set()
        for text in texts:
            # Skip empty, None, or NaN values
            if text and str(text).lower() not in ['nan', 'none', '']:
                chars.update(list(str(text)))
        
        chars = sorted(list(chars))
        
        self.char2idx = {char: idx + 1 for idx, char in enumerate(chars)}
        self.idx2char = {idx + 1: char for idx, char in enumerate(chars)}
        self.idx2char[0] = ''
        
        print(f"Vocabulary size: {len(self.char2idx)} characters")
        
    def encode(self, text):
        return [self.char2idx.get(char, 0) for char in text]
    
    def decode_ctc(self, indices):
        chars = []
        prev_idx = None
        for idx in indices:
            if idx != self.blank_idx and idx != prev_idx:
                if idx in self.idx2char:
                    chars.append(self.idx2char[idx])
            prev_idx = idx
        return ''.join(chars)
    
    def num_classes(self):
        return len(self.char2idx) + 1

class WordDataset(Dataset):
    def __init__(self, df, images_path, label_encoder, transform=None):
        self.df = df.reset_index(drop=True)
        self.images_path = Path(images_path)
        self.label_encoder = label_encoder
        self.transform = transform
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        filename = row['filename']
        transcript = str(row['transcription'])
        
        # Clean filename - handle both Windows and Linux paths
        filename = filename.replace('\\', '/')
        filename = os.path.basename(filename)
        
        if not filename.endswith('.png'):
            filename = f"{filename}.png"
        
        # Parse filename to construct directory structure
        parts = filename.replace('.png', '').split('-')
        if len(parts) >= 2:
            form = parts[0]
            writer = parts[1]
            subdir = f"{form}/{form}-{writer}"
            img_path = self.images_path / subdir / filename
        else:
            img_path = self.images_path / filename
        
        # Check if file exists before trying to read
        if not img_path.exists():
            # Create dummy image silently (file doesn't exist)
            image = np.zeros((Config.STAGE2_IMG_HEIGHT, 100), dtype=np.uint8)
        else:
            # Read the image
            image = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            
            # If reading failed despite file existing (corrupted file)
            if image is None:
                image = np.zeros((Config.STAGE2_IMG_HEIGHT, 100), dtype=np.uint8)
        
        h, w = image.shape
        target_h = Config.STAGE2_IMG_HEIGHT
        target_w = int(w * target_h / h)
        target_w = max(Config.STAGE2_MIN_WIDTH, min(target_w, Config.STAGE2_MAX_WIDTH))
        
        image = cv2.resize(image, (target_w, target_h))
        image = image.astype(np.float32) / 255.0
        
        if self.transform:
            image = self.transform(image)
        else:
            image = torch.FloatTensor(image).unsqueeze(0)
        
        label = self.label_encoder.encode(transcript)
        label = torch.LongTensor(label)
        
        return image, label, transcript, target_w

def collate_fn(batch):
    images, labels, transcripts, widths = zip(*batch)
    
    max_width = max(widths)
    batch_size = len(images)
    
    padded_images = torch.zeros(batch_size, 1, Config.STAGE2_IMG_HEIGHT, max_width)
    
    for i, (img, w) in enumerate(zip(images, widths)):
        padded_images[i, :, :, :w] = img
    
    label_lengths = torch.LongTensor([len(label) for label in labels])
    labels = torch.cat(labels)
    img_widths = torch.LongTensor(widths)
    
    return padded_images, labels, label_lengths, transcripts, img_widths

def train_character_cnn(config):
    print("\n" + "="*80)
    print("STAGE 1: Training CNN on Character Dataset")
    print("="*80)
    
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((config.STAGE1_IMG_SIZE, config.STAGE1_IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    
    dataset = datasets.ImageFolder(config.CHAR_DATASET_PATH, transform=transform)
    print(f"Loaded {len(dataset)} character images in {len(dataset.classes)} classes")
    
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config.STAGE1_BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.STAGE1_BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY
    )
    
    num_classes = len(dataset.classes)
    model = CharacterCNN(num_classes=num_classes).to(config.DEVICE)
    
    print(f"Model created with {num_classes} classes")
    print(f"Using device: {config.DEVICE}")
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config.STAGE1_LR, weight_decay=config.WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)
    
    scaler = torch.amp.GradScaler('cuda') if config.USE_AMP else None
    
    # Metrics tracking
    metrics = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }
    
    best_val_acc = 0.0
    
    for epoch in range(config.STAGE1_EPOCHS):
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config.STAGE1_EPOCHS}")
        for images, labels in pbar:
            images, labels = images.to(config.DEVICE), labels.to(config.DEVICE)
            
            optimizer.zero_grad()
            
            if config.USE_AMP:
                with torch.amp.autocast('cuda'):
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()
            
            pbar.set_postfix({
                'loss': f'{train_loss/len(train_loader):.4f}',
                'acc': f'{100.*train_correct/train_total:.2f}%'
            })
        
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(config.DEVICE), labels.to(config.DEVICE)
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
        
        val_acc = 100. * val_correct / val_total
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        train_acc = 100. * train_correct / train_total
        
        # Track metrics
        metrics['train_loss'].append(avg_train_loss)
        metrics['train_acc'].append(train_acc)
        metrics['val_loss'].append(avg_val_loss)
        metrics['val_acc'].append(val_acc)
        
        print(f"Epoch {epoch+1}/{config.STAGE1_EPOCHS} - Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.2f}%, Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        
        scheduler.step(val_acc)
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'num_classes': num_classes
            }, config.CNN_CHECKPOINT)
            print(f"✓ Saved best model with accuracy: {val_acc:.2f}%")
    
    # Save final metrics and plots for Stage 1
    os.makedirs(config.PLOTS_DIR, exist_ok=True)
    os.makedirs(config.METRICS_DIR, exist_ok=True)
    
    plot_training_curves(metrics, 
                        os.path.join(config.PLOTS_DIR, 'stage1_training_curves.png'),
                        title='Stage 1: Character CNN Training')
    save_metrics_json(metrics, os.path.join(config.METRICS_DIR, 'stage1_metrics.json'))
    
    # Generate confusion matrix on validation set
    print("\nGenerating confusion matrix for validation set...")
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc="Computing predictions"):
            images = images.to(config.DEVICE)
            outputs = model(images)
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
    
    plot_confusion_matrix(
        all_labels, 
        all_preds, 
        dataset.classes,
        os.path.join(config.PLOTS_DIR, 'stage1_confusion_matrix.png'),
        title='Stage 1: Character Classification Confusion Matrix'
    )
    
    print(f"\nStage 1 Complete! Best validation accuracy: {best_val_acc:.2f}%")
    return model

def train_crnn_with_pretrained_cnn(pretrained_cnn, config):
    print("\n" + "="*80)
    print("STAGE 2: Training CRNN on Word Dataset with Pretrained CNN")
    print("="*80)
    
    print("Loading word dataset...")
    df = pd.read_csv(config.WORD_LABELS_CSV)
    
    # Remove rows with missing transcriptions
    df = df.dropna(subset=['transcription'])
    df = df[df['transcription'].astype(str).str.strip() != '']
    
    print(f"Loaded {len(df)} word samples")
    
    # Check for missing image files and filter them out
    print("Checking for missing image files...")
    images_path = Path(config.WORD_IMAGES_PATH)
    missing_files = []
    valid_indices = []
    
    for idx, row in df.iterrows():
        filename = str(row['filename']).replace('\\', '/').replace('.png', '') + '.png'
        filename = os.path.basename(filename)
        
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
        else:
            missing_files.append(filename)
    
    if missing_files:
        print(f"Warning: Found {len(missing_files)} missing image files (will be filtered out)")
        if len(missing_files) <= 10:
            print(f"Missing files: {missing_files}")
        else:
            print(f"First 10 missing files: {missing_files[:10]}")
        
        # Filter dataframe to only include valid files
        df = df.loc[valid_indices].reset_index(drop=True)
        print(f"Filtered dataset: {len(df)} samples with existing images")
    else:
        print("All image files found!")
    
    label_encoder = LabelEncoder()
    label_encoder.build_vocab(df['transcription'].astype(str).tolist())
    
    train_size = int(config.TRAIN_SPLIT * len(df))
    val_size = int(config.VAL_SPLIT * len(df))
    
    train_df = df[:train_size]
    val_df = df[train_size:train_size + val_size]
    test_df = df[train_size + val_size:]
    
    print(f"Split: {len(train_df)} train, {len(val_df)} val, {len(test_df)} test")
    
    train_dataset = WordDataset(train_df, config.WORD_IMAGES_PATH, label_encoder)
    val_dataset = WordDataset(val_df, config.WORD_IMAGES_PATH, label_encoder)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.STAGE2_BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY,
        collate_fn=collate_fn
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.STAGE2_BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY,
        collate_fn=collate_fn
    )
    
    model = CRNN_WithPretrainedCNN(
        pretrained_cnn=pretrained_cnn,
        num_chars=label_encoder.num_classes(),
        img_height=config.STAGE2_IMG_HEIGHT,
        lstm_hidden=config.LSTM_HIDDEN_SIZE,
        lstm_layers=config.NUM_LSTM_LAYERS
    ).to(config.DEVICE)
    
    print(f"CRNN model created with {label_encoder.num_classes()} character classes")
    
    if config.FREEZE_CNN_INITIALLY:
        model.freeze_cnn()
        print(f"📌 CNN will be frozen for first {config.UNFREEZE_AFTER_EPOCHS} epochs")
        print("   Only RNN and FC layers will be trained initially")
    
    criterion = nn.CTCLoss(blank=0, reduction='mean', zero_infinity=True)
    optimizer = optim.Adam(model.parameters(), lr=config.STAGE2_LR, weight_decay=config.WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    
    scaler = torch.amp.GradScaler('cuda') if config.USE_AMP else None
    
    # Metrics tracking
    metrics = {
        'train_loss': [],
        'val_loss': [],
        'train_cer': [],
        'val_cer': [],
        'train_wer': [],
        'val_wer': [],
        'val_exact_match': []
    }
    
    best_val_loss = float('inf')
    best_val_cer = float('inf')
    
    for epoch in range(config.STAGE2_EPOCHS):
        if config.FREEZE_CNN_INITIALLY and epoch == config.UNFREEZE_AFTER_EPOCHS:
            model.unfreeze_cnn()
            optimizer = optim.Adam(model.parameters(), lr=config.STAGE2_LR * 0.1, weight_decay=config.WEIGHT_DECAY)
            print(f"🔧 Reduced learning rate to {config.STAGE2_LR * 0.1} for fine-tuning")
        
        model.train()
        train_loss = 0
        train_cer_total = 0
        train_wer_total = 0
        train_samples = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config.STAGE2_EPOCHS}")
        for images, labels, label_lengths, transcripts, img_widths in pbar:
            images = images.to(config.DEVICE)
            labels = labels.to(config.DEVICE)
            label_lengths = label_lengths.to(config.DEVICE)
            
            # Sequence length is W/4 with new architecture (3 pooling ops on width)
            seq_lengths = (img_widths // 4).to(config.DEVICE)
            
            optimizer.zero_grad()
            
            if config.USE_AMP:
                with torch.amp.autocast('cuda'):
                    outputs = model(images)
                    loss = criterion(outputs, labels, seq_lengths, label_lengths)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(images)
                loss = criterion(outputs, labels, seq_lengths, label_lengths)
                loss.backward()
                optimizer.step()
            
            train_loss += loss.item()
            
            # Calculate CER and WER for training batch
            _, max_indices = outputs.max(2)
            max_indices = max_indices.permute(1, 0)
            
            for i, transcript in enumerate(transcripts):
                prediction = label_encoder.decode_ctc(max_indices[i].cpu().numpy())
                train_cer_total += calculate_cer(prediction, transcript)
                train_wer_total += calculate_wer(prediction, transcript)
                train_samples += 1
            
            pbar.set_postfix({
                'loss': f'{train_loss/len(train_loader):.4f}',
                'cer': f'{train_cer_total/train_samples:.4f}'
            })
        
        model.eval()
        val_loss = 0
        val_cer_total = 0
        val_wer_total = 0
        correct = 0
        total = 0
        char_confusions = defaultdict(int)  # Track character-level confusions
        
        with torch.no_grad():
            for images, labels, label_lengths, transcripts, img_widths in val_loader:
                images = images.to(config.DEVICE)
                labels = labels.to(config.DEVICE)
                label_lengths = label_lengths.to(config.DEVICE)
                # Sequence length is W/4 with new architecture
                seq_lengths = (img_widths // 4).to(config.DEVICE)
                
                outputs = model(images)
                loss = criterion(outputs, labels, seq_lengths, label_lengths)
                val_loss += loss.item()
                
                _, max_indices = outputs.max(2)
                max_indices = max_indices.permute(1, 0)
                
                for i, transcript in enumerate(transcripts):
                    prediction = label_encoder.decode_ctc(max_indices[i].cpu().numpy())
                    val_cer_total += calculate_cer(prediction, transcript)
                    val_wer_total += calculate_wer(prediction, transcript)
                    
                    # Track character-level confusions
                    for j, (pred_char, true_char) in enumerate(zip(prediction, transcript)):
                        if pred_char != true_char:
                            char_confusions[(true_char, pred_char)] += 1
                    
                    if prediction == transcript:
                        correct += 1
                    total += 1
        
        # Calculate average metrics
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        avg_train_cer = train_cer_total / train_samples
        avg_val_cer = val_cer_total / total
        avg_train_wer = train_wer_total / train_samples
        avg_val_wer = val_wer_total / total
        exact_match_acc = 100. * correct / total
        
        # Track metrics
        metrics['train_loss'].append(avg_train_loss)
        metrics['val_loss'].append(avg_val_loss)
        metrics['train_cer'].append(avg_train_cer)
        metrics['val_cer'].append(avg_val_cer)
        metrics['train_wer'].append(avg_train_wer)
        metrics['val_wer'].append(avg_val_wer)
        metrics['val_exact_match'].append(exact_match_acc)
        
        print(f"Epoch {epoch+1}/{config.STAGE2_EPOCHS}:")
        print(f"  Train - Loss: {avg_train_loss:.4f}, CER: {avg_train_cer:.4f}, WER: {avg_train_wer:.4f}")
        print(f"  Val   - Loss: {avg_val_loss:.4f}, CER: {avg_val_cer:.4f}, WER: {avg_val_wer:.4f}, Exact Match: {exact_match_acc:.2f}%")
        
        scheduler.step(avg_val_loss)
        
        if avg_val_cer < best_val_cer:
            best_val_cer = avg_val_cer
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': avg_val_loss,
                'val_cer': avg_val_cer,
                'val_wer': avg_val_wer,
                'exact_match_acc': exact_match_acc,
                'label_encoder': label_encoder
            }, config.FINAL_MODEL_PATH)
            print(f"✓ Saved best model - CER: {avg_val_cer:.4f}, WER: {avg_val_wer:.4f}, Exact Match: {exact_match_acc:.2f}%")
    
    # Save final metrics and plots for Stage 2
    plot_training_curves(metrics, 
                        os.path.join(config.PLOTS_DIR, 'stage2_training_curves.png'),
                        title='Stage 2: CRNN Word Recognition Training')
    save_metrics_json(metrics, os.path.join(config.METRICS_DIR, 'stage2_metrics.json'))
    
    # Generate character confusion matrix
    print("\nGenerating character-level confusion analysis...")
    final_char_confusions = defaultdict(int)
    model.eval()
    
    with torch.no_grad():
        for images, labels, label_lengths, transcripts, img_widths in tqdm(val_loader, desc="Analyzing confusions"):
            images = images.to(config.DEVICE)
            outputs = model(images)
            _, max_indices = outputs.max(2)
            max_indices = max_indices.permute(1, 0)
            
            for i, transcript in enumerate(transcripts):
                prediction = label_encoder.decode_ctc(max_indices[i].cpu().numpy())
                
                # Align and track all character confusions
                max_len = max(len(prediction), len(transcript))
                pred_padded = prediction.ljust(max_len)
                true_padded = transcript.ljust(max_len)
                
                for pred_char, true_char in zip(pred_padded, true_padded):
                    if pred_char != true_char and true_char != ' ':
                        final_char_confusions[(true_char, pred_char)] += 1
    
    if final_char_confusions:
        plot_character_confusion_matrix(
            final_char_confusions,
            top_n=30,
            save_path=os.path.join(config.PLOTS_DIR, 'stage2_character_confusions.png'),
            title='Stage 2: Top 30 Character-Level Confusions'
        )
        
        # Save confusion data as JSON
        confusion_dict = {f"{true}->{pred}": count for (true, pred), count in final_char_confusions.items()}
        with open(os.path.join(config.METRICS_DIR, 'stage2_character_confusions.json'), 'w') as f:
            json.dump(confusion_dict, f, indent=4)
    
    print(f"\nStage 2 Complete! Best CER: {best_val_cer:.4f}, Best Loss: {best_val_loss:.4f}")
    return model

def verify_weight_transfer(pretrained_cnn, crnn_model):
    print("\n" + "="*80)
    print("VERIFYING WEIGHT TRANSFER")
    print("="*80)
    
    # Check if pretrained weights were transferred to conv1a
    pretrained_w = pretrained_cnn.conv1.weight.data
    transferred_w = crnn_model.conv1a.weight.data[:32, :, :, :]  # First 32 channels
    
    weights_match = torch.allclose(pretrained_w, transferred_w)
    
    if weights_match:
        print("✅ CNN weights successfully transferred!")
        print(f"   Conv1 weight sample (pretrained): {pretrained_w[0, 0, 0, :3].cpu().numpy()}")
        print(f"   Conv1a weight sample (CRNN): {transferred_w[0, 0, 0, :3].cpu().numpy()}")
    else:
        print("❌ WARNING: Weight transfer may have issues")
    
    # Count parameters correctly
    cnn_layers = [pretrained_cnn.conv1, pretrained_cnn.bn1,
                  pretrained_cnn.conv2, pretrained_cnn.bn2,
                  pretrained_cnn.conv3, pretrained_cnn.bn3,
                  pretrained_cnn.conv4, pretrained_cnn.bn4]
    cnn_params = sum(p.numel() for layer in cnn_layers for p in layer.parameters())
    
    total_params = sum(p.numel() for p in crnn_model.parameters())
    
    print(f"\n📊 Model Statistics:")
    print(f"   Pretrained CNN parameters: {cnn_params:,}")
    print(f"   Total CRNN parameters: {total_params:,}")
    print(f"   New parameters (expanded CNN + RNN + FC + Residual): {total_params - cnn_params:,}")
    print("="*80 + "\n")
    
    return weights_match

def main():
    config = Config()
    
    print("="*80)
    print("TWO-STAGE TRAINING PIPELINE WITH RESIDUAL LEARNING")
    print("="*80)
    print(f"Device: {config.DEVICE}")
    if config.USE_GPU:
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    
    if os.path.exists(config.CNN_CHECKPOINT):
        print(f"\nFound pretrained CNN at {config.CNN_CHECKPOINT}")
        response = input("Skip Stage 1 and load pretrained CNN? (y/n): ")
        if response.lower() == 'y':
            checkpoint = torch.load(config.CNN_CHECKPOINT, map_location=config.DEVICE)
            model = CharacterCNN(num_classes=checkpoint['num_classes'])
            model.load_state_dict(checkpoint['model_state_dict'])
            model.to(config.DEVICE)
            print(f"✓ Loaded pretrained CNN with {checkpoint['val_acc']:.2f}% accuracy")
        else:
            model = train_character_cnn(config)
    else:
        model = train_character_cnn(config)
    
    crnn_model = train_crnn_with_pretrained_cnn(model, config)
    
    verify_weight_transfer(model, crnn_model)
    
    print("\n" + "="*80)
    print("TWO-STAGE TRAINING COMPLETE!")
    print("="*80)
    print(f"Pretrained CNN saved at: {config.CNN_CHECKPOINT}")
    print(f"Final CRNN model saved at: {config.FINAL_MODEL_PATH}")

if __name__ == '__main__':
    main()
