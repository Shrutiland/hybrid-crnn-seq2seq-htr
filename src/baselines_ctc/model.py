"""
CRNN with Residual Blocks, Geometric Augmentation & CTC Beam Search
Final Optimized Version
"""

import os
import re
import pandas as pd
import numpy as np
from pathlib import Path
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from collections import defaultdict

# ============================================================================
# Configuration
# ============================================================================

class Config:
    # Paths
    WORKSPACE_PATH = Path(os.environ.get("HTR_DATA_DIR", "./data"))
    IMAGES_PATH = WORKSPACE_PATH / "processed_word_dataset"
    LABELS_CSV = WORKSPACE_PATH / "words.csv"
    
    # Checkpoints
    CHECKPOINT_DIR = WORKSPACE_PATH / "checkpoints_final"
    BEST_MODEL_PATH = CHECKPOINT_DIR / "best_crnn_model.pth"
    
    # Hardware
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    USE_GPU = torch.cuda.is_available()
    NUM_WORKERS = 4  # Optimized for Windows
    PIN_MEMORY = True
    
    # Training
    BATCH_SIZE = 64
    EPOCHS = 100
    LEARNING_RATE = 0.0005
    WEIGHT_DECAY = 1e-4
    
    # Inference (Beam Search)
    BEAM_WIDTH = 10  # Top 10 paths
    
    # Image
    IMG_HEIGHT = 64
    MIN_WIDTH = 32
    MAX_WIDTH = 512
    
    # Model
    LSTM_HIDDEN = 256
    DROPOUT = 0.2


# ============================================================================
# Augmentation (Geometric)
# ============================================================================

def apply_geometric_aug(image):
    h, w = image.shape
    
    # 1. Random Rotation (-5 to +5 degrees)
    if np.random.random() < 0.5:
        angle = np.random.uniform(-5, 5)
        M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1)
        image = cv2.warpAffine(image, M, (w, h), borderValue=255)

    # 2. Random Shear (Slant)
    if np.random.random() < 0.5:
        shear_factor = np.random.uniform(-0.2, 0.2)
        M = np.float32([[1, shear_factor, 0], [0, 1, 0]])
        # Calculate new width to prevent cutting off
        new_w = w + int(abs(shear_factor*h))
        image = cv2.warpAffine(image, M, (new_w, h), borderValue=255)

    # 3. Erosion/Dilation (Simulate thick/thin pens)
    if np.random.random() < 0.3:
        kernel = np.ones((2,2), np.uint8)
        if np.random.random() < 0.5:
            image = cv2.erode(image, kernel, iterations=1) # Thinner
        else:
            image = cv2.dilate(image, kernel, iterations=1) # Thicker

    return image


# ============================================================================
# Utils, Encoding & Beam Search
# ============================================================================

class LabelEncoder:
    def __init__(self):
        self.char2idx = {}
        self.idx2char = {}
        self.blank_idx = 0

    def build_vocab(self, texts):
        chars = set()
        for text in texts:
            chars.update(list(text))
        chars = sorted(list(chars))
        
        # 0 is reserved for CTC Blank
        self.char2idx = {char: idx + 1 for idx, char in enumerate(chars)}
        self.idx2char = {idx + 1: char for idx, char in enumerate(chars)}
        self.idx2char[0] = ''
        
        print(f"Vocab Size: {len(self.char2idx)}")

    def encode(self, text):
        return [self.char2idx[char] for char in text if char in self.char2idx]

    def decode_greedy(self, indices):
        res = []
        prev = None
        for idx in indices:
            if idx != self.blank_idx and idx != prev:
                if idx in self.idx2char:
                    res.append(self.idx2char[idx])
            prev = idx
        return ''.join(res)
    
    def num_classes(self):
        return len(self.char2idx) + 1

def ctc_prefix_beam_search(ctc_probs, beam_width=10, blank_idx=0):
    """Pure Python CTC Beam Search"""
    total_steps, num_classes = ctc_probs.shape
    beam = {(tuple(),): 1.0} 
    
    for t in range(total_steps):
        next_beam = defaultdict(float)
        step_probs = ctc_probs[t]
        top_k_indices = np.argsort(step_probs)[-beam_width:] 
        
        for prefix, prob in beam.items():
            real_prefix = prefix[0] if len(prefix) > 0 else ()
            last_token = prefix[-1] if len(prefix) > 1 else None
            
            for char_idx in top_k_indices:
                p = step_probs[char_idx]
                if p < 1e-4: continue 
                
                new_prob = prob * p
                
                if char_idx == blank_idx:
                    new_key = (real_prefix, blank_idx)
                    next_beam[new_key] += new_prob
                else:
                    if len(real_prefix) > 0 and real_prefix[-1] == char_idx and last_token != blank_idx:
                        new_key = (real_prefix, char_idx)
                        next_beam[new_key] += new_prob
                    else:
                        new_real_prefix = real_prefix + (char_idx,)
                        new_key = (new_real_prefix, char_idx)
                        next_beam[new_key] += new_prob

        sorted_beam = sorted(next_beam.items(), key=lambda x: x[1], reverse=True)
        beam = dict(sorted_beam[:beam_width])

    best_tuple = list(beam.keys())[0][0]
    return list(best_tuple)

# ============================================================================
# Data Cleaning & Loading
# ============================================================================

def clean_dataset(df):
    """Strictly filter out non-alphanumeric samples"""
    print(f"Original samples: {len(df)}")
    df = df.dropna(subset=['transcription'])
    mask = df['transcription'].astype(str).str.match(r'^[a-zA-Z0-9]+$')
    df_clean = df[mask].copy()
    print(f"Cleaned samples (alphanumeric only): {len(df_clean)}")
    return df_clean

class WordDataset(Dataset):
    def __init__(self, df, images_path, label_encoder, augment=False):
        self.df = df.reset_index(drop=True)
        self.images_path = Path(images_path)
        self.label_encoder = label_encoder
        self.augment = augment

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        fname = str(row['filename'])
        text = str(row['transcription'])
        
        parts = fname.split('-')
        if len(parts) >= 2:
            img_path = self.images_path / parts[0] / f"{parts[0]}-{parts[1]}" / f"{fname}.png"
        else:
            img_path = self.images_path / f"{fname}.png"
            
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        
        # Fallback for missing/corrupt
        if img is None:
            img = np.zeros((Config.IMG_HEIGHT, 64), dtype=np.uint8)
            text = ""

        # Apply Geometric Augmentation BEFORE resizing
        if self.augment:
             img = apply_geometric_aug(img)

        # Resize
        h, w = img.shape
        target_h = Config.IMG_HEIGHT
        target_w = int(w * (target_h / h))
        target_w = max(Config.MIN_WIDTH, min(target_w, Config.MAX_WIDTH))
        
        img = cv2.resize(img, (target_w, target_h))
        img = img.astype(np.float32) / 255.0
        
        # Additional brightness aug (optional but good)
        if self.augment and np.random.random() < 0.5:
             img = img * np.random.uniform(0.8, 1.2)
             img = np.clip(img, 0, 1)

        img_tensor = torch.FloatTensor(img).unsqueeze(0)
        label = self.label_encoder.encode(text)
        
        return img_tensor, torch.LongTensor(label), text, target_w

def collate_fn(batch):
    images, labels, texts, widths = zip(*batch)
    max_w = max(widths)
    batch_size = len(images)
    
    padded_imgs = torch.zeros(batch_size, 1, Config.IMG_HEIGHT, max_w)
    for i, (img, w) in enumerate(zip(images, widths)):
        padded_imgs[i, :, :, :w] = img
        
    targets = torch.cat(labels)
    target_lens = torch.LongTensor([len(l) for l in labels])
    # CNN downsamples width by 4 (2x2 pool, 2x2 pool, 2x1 pool)
    input_lens = torch.LongTensor([w // 4 for w in widths])
    
    return padded_imgs, targets, input_lens, target_lens, texts

# ============================================================================
# Residual Model
# ============================================================================

class ResidualBlock(nn.Module):
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_c != out_c:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_c, out_c, 1, stride, bias=False),
                nn.BatchNorm2d(out_c)
            )

    def forward(self, x):
        return self.relu(self.bn2(self.conv2(self.relu(self.bn1(self.conv1(x))))) + self.shortcut(x))

class CRNN(nn.Module):
    def __init__(self, num_chars, hidden_size=256):
        super().__init__()
        self.layer1 = nn.Sequential(nn.Conv2d(1, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2, 2))
        self.layer2 = nn.Sequential(ResidualBlock(64, 128), nn.MaxPool2d(2, 2))
        self.layer3 = nn.Sequential(ResidualBlock(128, 256), ResidualBlock(256, 256), nn.MaxPool2d((2, 1)))
        
        self.rnn = nn.LSTM(256 * 8, hidden_size, 2, bidirectional=True, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_size * 2, num_chars)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, x):
        x = self.layer3(self.layer2(self.layer1(x)))
        b, c, h, w = x.size()
        x = x.permute(0, 3, 1, 2).reshape(b, w, c * h)
        x, _ = self.rnn(x)
        x = self.fc(x)
        return torch.nn.functional.log_softmax(x, dim=2).permute(1, 0, 2)

# ============================================================================
# Training & Validation
# ============================================================================

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    pbar = tqdm(loader, desc="Training")
    
    for images, targets, input_lens, target_lens, _ in pbar:
        images, targets = images.to(device), targets.to(device)
        input_lens, target_lens = input_lens.to(device), target_lens.to(device)
        
        # Safety Check
        if not (input_lens >= target_lens).all(): 
            continue
            
        optimizer.zero_grad()
        loss = criterion(model(images), targets, input_lens, target_lens)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        
        total_loss += loss.item()
        pbar.set_postfix({'loss': f"{loss.item():.4f}"})
        
    return total_loss / len(loader)

def validate(model, loader, criterion, encoder, device):
    model.eval()
    total_loss = 0
    correct_beam = 0
    total_words = 0
    
    print("\nValidating (Beam Search)...")
    
    with torch.no_grad():
        for images, targets, input_lens, target_lens, texts in tqdm(loader):
            images, targets = images.to(device), targets.to(device)
            input_lens, target_lens = input_lens.to(device), target_lens.to(device)
            
            log_probs = model(images) 
            loss = criterion(log_probs, targets, input_lens, target_lens)
            total_loss += loss.item()
            
            # Beam Search Decoding
            probs = torch.exp(log_probs).permute(1, 0, 2).cpu().numpy()
            
            for i, prob_matrix in enumerate(probs):
                target_text = texts[i]
                valid_len = input_lens[i].item()
                valid_prob_matrix = prob_matrix[:valid_len]
                
                beam_indices = ctc_prefix_beam_search(
                    valid_prob_matrix, 
                    beam_width=Config.BEAM_WIDTH
                )
                
                beam_decoded = "".join([encoder.idx2char[idx] for idx in beam_indices])
                
                if beam_decoded == target_text:
                    correct_beam += 1
                total_words += 1
                
    acc_beam = correct_beam / total_words if total_words > 0 else 0
    print(f"Beam Accuracy: {acc_beam:.2%}")
    return total_loss / len(loader), acc_beam

# ============================================================================
# Main
# ============================================================================

def main():
    torch.backends.cudnn.benchmark = True
    os.makedirs(Config.CHECKPOINT_DIR, exist_ok=True)
    
    # 1. Clean Data
    df = clean_dataset(pd.read_csv(Config.LABELS_CSV))
    
    # 2. Build Vocab
    encoder = LabelEncoder()
    encoder.build_vocab(df['transcription'].values)
    
    # 3. Split
    train_df = df.sample(frac=0.9, random_state=42)
    val_df = df.drop(train_df.index)
    
    # 4. Loaders
    train_loader = DataLoader(
        WordDataset(train_df, Config.IMAGES_PATH, encoder, augment=True),
        batch_size=Config.BATCH_SIZE, shuffle=True, num_workers=Config.NUM_WORKERS, 
        collate_fn=collate_fn, pin_memory=Config.PIN_MEMORY
    )
    val_loader = DataLoader(
        WordDataset(val_df, Config.IMAGES_PATH, encoder, augment=False),
        batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=Config.NUM_WORKERS, 
        collate_fn=collate_fn
    )
    
    # 5. Model
    model = CRNN(encoder.num_classes(), Config.LSTM_HIDDEN).to(Config.DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=Config.LEARNING_RATE, weight_decay=Config.WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'max', patience=3, factor=0.5)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    
    # 6. Train
    best_acc = 0.0
    for epoch in range(Config.EPOCHS):
        print(f"\n--- Epoch {epoch+1}/{Config.EPOCHS} ---")
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, Config.DEVICE)
        val_loss, val_acc = validate(model, val_loader, criterion, encoder, Config.DEVICE)
        
        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        scheduler.step(val_acc)
        
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), Config.BEST_MODEL_PATH)
            print(f"--> NEW BEST MODEL SAVED! (Acc: {val_acc:.2%})")

if __name__ == '__main__':
    main()