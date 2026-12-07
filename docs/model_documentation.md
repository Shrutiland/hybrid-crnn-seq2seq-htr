# Complete Documentation: Handwriting Recognition Model (model_monolithic.py)

## Table of Contents
1. [Overview](#overview)
2. [Configuration Settings](#configuration-settings)
3. [Special Tokens](#special-tokens)
4. [Core Components](#core-components)
5. [Data Pipeline](#data-pipeline)
6. [Model Architecture](#model-architecture)
7. [Training Process](#training-process)
8. [Evaluation & Metrics](#evaluation--metrics)
9. [Anti-Overfitting Techniques](#anti-overfitting-techniques)
10. [Usage Examples](#usage-examples)

---

## Overview

This is a **CRNN (Convolutional Recurrent Neural Network) with Seq2Seq Attention** model specifically designed for **handwriting recognition** on the IAM Handwriting Dataset.

### What does it do?
The model reads handwritten word images and converts them into text (like OCR - Optical Character Recognition).

**Example:**
- **Input:** An image of handwritten word "hello"
- **Output:** Text string "hello"

### Key Features
- ✅ **Seq2Seq with Bahdanau Attention**: Model "looks" at different parts of the image while predicting each character
- ✅ **Multiple Anti-Overfitting Techniques**: EMA, SWA, DropPath, Label Smoothing
- ✅ **Teacher Forcing with Decay**: Gradually teaches model to be independent
- ✅ **Beam Search Decoding**: Finds best prediction sequences
- ✅ **Hardware Optimized**: Tuned for RTX 2060 (6GB VRAM) + Ryzen 5 5600X

---

## Configuration Settings

### File Paths
```python
LABELS_CSV = DATA_DIR / "words.csv"                       # CSV with image names and text
IMAGES_PATH = DATA_DIR / "processed_word_dataset"          # Folder with images
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints_anti_overfit"   # Where models are saved
```

**Note:** `DATA_DIR` and `OUTPUT_DIR` come from the `HTR_DATA_DIR` / `HTR_OUTPUT_DIR` environment variables. Use a local drive (not a synced/network folder) for faster training.

### Hardware Settings
```python
BATCH_SIZE = 32        # Number of images processed together (32 works well for 6GB GPU)
USE_AMP = True         # Automatic Mixed Precision - makes training faster on modern GPUs
NUM_WORKERS = 0        # Best for Windows (no multiprocessing overhead)
```

**Example:** With batch size 32, the model looks at 32 handwritten words at once, learns from them, then moves to the next 32.

### Training Parameters
```python
EPOCHS = 150           # How many times to go through entire dataset
LEARNING_RATE = 0.001  # How big steps the model takes when learning
DROPOUT = 0.3          # Randomly turn off 30% of connections to prevent overfitting
PATIENCE = 30          # Stop if no improvement for 30 epochs
```

**What is Dropout?**
Imagine studying with 30% of your notes covered randomly - you learn to understand concepts deeply rather than memorizing specific notes. Same idea here!

### Image Dimensions
```python
IMG_HEIGHT = 64        # All images resized to 64 pixels tall
MIN_WIDTH = 32         # Shortest allowed width
MAX_WIDTH = 512        # Longest allowed width
```

**Example:** A very wide handwritten word like "congratulations" might be 400 pixels wide, while "hi" might be only 50 pixels wide.

### Model Architecture
```python
ENCODER_HIDDEN = 256   # Size of encoder's memory
DECODER_HIDDEN = 256   # Size of decoder's memory
ATTENTION_HIDDEN = 128 # Size of attention mechanism
```

**Simple Analogy:** Think of these as the "brain capacity" at each stage. Bigger numbers = more memory but slower training.

---

## Special Tokens

The model uses 4 special symbols to structure the text:

```python
PAD = '<PAD>'  # Padding - fills empty space (like blank pages in a book)
SOS = '<SOS>'  # Start of Sequence - "sentence begins here"
EOS = '<EOS>'  # End of Sequence - "sentence ends here"
UNK = '<UNK>'  # Unknown - for characters the model hasn't seen
```

**Example Encoding:**
- Text: "cat"
- Encoded: `[<SOS>, 'c', 'a', 't', <EOS>]`
- Numbers: `[1, 15, 23, 45, 2]` (each character gets a number)

---

## Core Components

### 1. Exponential Moving Average (EMA)

**What is it?**
EMA keeps a smoothed copy of the model's weights. Instead of using the most recent weights (which might be noisy), it uses an average over time.

**Why it helps:**
- Reduces impact of sudden bad updates
- Makes model more stable
- Often gives better test performance

**How it works:**
```python
EMA_DECAY = 0.999  # 99.9% of old value, 0.1% of new value

# Each update:
shadow_weight = 0.999 * shadow_weight + 0.001 * new_weight
```

**Analogy:** Like checking your weight - daily fluctuations are noisy, but weekly average gives true trend.

### 2. Stochastic Weight Averaging (SWA)

**What is it?**
SWA averages the model weights over the last part of training.

**When it starts:** Epoch 100 (out of 150)

**Why it helps:**
- Finds flatter, more generalizable solutions
- Often improves final accuracy by 1-2%

**Example:**
```
Epoch 100 weights → Average
Epoch 101 weights → Update average
Epoch 102 weights → Update average
...
Final model = This averaged version
```

### 3. Cosine Annealing with Warmup

**What is it?**
A learning rate schedule that:
1. **Warmup** (first 10 epochs): Slowly increases learning rate
2. **Cosine Decay**: Gradually decreases in a smooth curve

**Why it helps:**
- Warmup prevents early instability
- Smooth decay helps fine-tune at the end

**Visual Pattern:**
```
LR
^
|     /‾‾‾\___
|    /         \___
|   /              \___
|  /                   \
+-----------------------> Epochs
  Warmup    Cosine Decay
```

### 4. Layer-wise Learning Rate Decay

**What is it?**
Different parts of the model learn at different speeds:
- **CNN Encoder**: 0.001 × 0.95³ = 0.000857 (slowest)
- **LSTM Encoder**: 0.001 × 0.95² = 0.000903
- **Bridge Layers**: 0.001 × 0.95 = 0.000950
- **Decoder**: 0.001 (fastest)

**Why it helps:**
Early layers (CNN) learn basic features like edges - these shouldn't change much. Later layers (Decoder) learn specific patterns and need to adapt more.

**Analogy:** Like adjusting volume on different instruments - bass stays steady while treble adjusts more.

---

## Data Pipeline

### Dataset CSV Format
The CSV file has 2 columns:
```
filename, transcription
a01-000u-00.png, "word"
a01-000u-01.png, "transcription"
```

### Data Cleaning Steps

1. **Remove Empty Labels**
   ```python
   df = df[df['transcription'].str.len() > 0]  # Remove rows with no text
   ```

2. **Length Filter**
   ```python
   df = df[df['transcription'].str.len() <= 30]  # Max 30 characters
   ```
   **Why?** IAM words are usually short. Very long ones are likely errors.

3. **Data Split** (70/15/15)
   - 70% Training (model learns from these)
   - 15% Validation (checks performance during training)
   - 15% Test (final evaluation - never seen during training)

### Image Preprocessing

**Step 1: Load Image**
```python
image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)  # Load as grayscale
image = image / 255.0  # Scale from 0-255 to 0-1
```

**Step 2: Augmentation (Training Only)**
```python
if training:
    - Random rotation: ±5 degrees (simulates tilted writing)
    - Gaussian blur: Simulates poor image quality
    - Brightness change: ±15% (simulates lighting)
    - Cutout: Random black rectangles (makes model robust)
    - Noise: Small random pixels (simulates scanner artifacts)
```

**Step 3: Resize**
```python
# Keep aspect ratio, resize to height 64
scale = 64 / original_height
new_width = original_width * scale
image = resize(image, (new_width, 64))
```

**Example:**
- Original: 100×50 pixels
- Scale: 64/50 = 1.28
- Result: 128×64 pixels

**Step 4: Dynamic Padding**
```python
# Pad all images in batch to same width (rounded to multiple of 32)
max_width = 256  # Largest image in batch
padded_image = pad_right(image, max_width)  # Add black pixels on right
```

### Collate Function (Batching)

Groups images into batches intelligently:

```python
# Images with widths: [150, 200, 180, 165]
# Bucket to nearest 32: 200 → 224
# Pad all to 224 width
# Result: Batch of 4 images, all 64×224
```

**Why buckets?** CUDA (GPU library) runs faster when it sees consistent sizes. Buckets limit to ~16 possible sizes instead of hundreds.

---

## Model Architecture

The model has 3 main parts:

### 1. CNN Encoder (Image → Features)

**What it does:** Extracts visual features from the image.

**Architecture:**
```
Input: [Batch, 1, 64, Width]  # Grayscale images

Block 1: Conv → BatchNorm → ReLU → MaxPool
  → [Batch, 64, 32, Width/2]

Block 2: ResidualBlock + MaxPool
  → [Batch, 128, 16, Width/4]

Block 3: 2× ResidualBlock + MaxPool (height only)
  → [Batch, 256, 8, Width/4]

Block 4: ResidualBlock + MaxPool (height only)
  → [Batch, 512, 4, Width/4]

AdaptivePool: Squeeze height to 1
  → [Batch, 512, 1, Width/4]

Reshape: 
  → [Batch, Width/4, 512]  # Sequence of feature vectors
```

**Example:**
- Input: 64×256 image
- After CNN: 64 feature vectors (256/4=64), each with 512 numbers
- Each feature vector represents a "column" of the image

**What is ResidualBlock?**
A block with a "shortcut" connection that helps training deep networks:
```
Input ─┬─→ Conv → BatchNorm → ReLU → Conv → BatchNorm ─┬→ Output
       │                                                  │
       └─────────────────────────────────────────────────┘
                      Shortcut (Identity)
```

### 2. LSTM Encoder (Features → Context)

**What it does:** Reads the feature sequence left-to-right and right-to-left to understand context.

**Architecture:**
```python
Input: [Batch, Sequence, 512]

Bidirectional LSTM (2 layers):
  - Forward LSTM: Reads left → right
  - Backward LSTM: Reads right → left
  
Output: [Batch, Sequence, 512]
Hidden: [4, Batch, 256]  # 2 layers × 2 directions
```

**Why Bidirectional?**
Consider the word "read":
- Looking left → right: "r-e-a-d" (present tense)
- Looking right → left: "d-a-e-r" might hint it's past tense
- Both directions → Better understanding!

### 3. Attention Decoder (Context → Text)

**What it does:** Generates text one character at a time, "attending" to relevant parts of the image.

**Bahdanau Attention Mechanism:**
```python
1. Project encoder outputs: [Batch, Seq, 512] → [Batch, Seq, 128]
2. Project decoder hidden: [Batch, 256] → [Batch, 128]
3. Combine: encoder_proj + decoder_proj → [Batch, Seq, 128]
4. Calculate energy: tanh(combined) → [Batch, Seq, 1]
5. Softmax: Get attention weights [Batch, Seq]
6. Weighted sum: attention_weights × encoder_outputs → context vector
```

**Visual Example:**
```
Image:  [h] [e] [l] [l] [o]
         ↓   ↓   ↓   ↓   ↓
Attention: 0.1 0.05 0.05 0.7 0.1  (predicting 'l', focuses on position 4)
Context: Weighted average of features
Output: 'l'
```

**Decoder Step:**
```python
At each time step t:
1. Embed previous character: embedding(prev_char) → [Batch, 256]
2. Get context via attention: context → [Batch, 512]
3. Combine: concat(embedding, context) → [Batch, 768]
4. LSTM step: (hidden, cell) = LSTM(combined)
5. Project to vocabulary: Linear(concat(hidden, context)) → [Batch, num_chars]
6. Pick character: argmax or beam search
```

### Complete Forward Pass Example

**Input:** Image of "cat"

```
1. CNN Encoder:
   64×128 image → 32 feature vectors (128/4)
   
2. LSTM Encoder:
   32 features → 32 contextualized features
   
3. Decoder:
   Step 1: <SOS> + attention → 'c'  (attention focuses on left)
   Step 2: 'c' + attention → 'a'    (attention moves middle)
   Step 3: 'a' + attention → 't'    (attention focuses right)
   Step 4: 't' + attention → <EOS>  (attention spreads out)
   
Output: "cat"
```

---

## Training Process

### Loss Function

**CrossEntropyLoss with Label Smoothing:**
```python
criterion = nn.CrossEntropyLoss(
    ignore_index=0,      # Don't count <PAD> tokens
    label_smoothing=0.1  # 10% smoothing
)
```

**What is Label Smoothing?**
Instead of saying "100% sure this is 'a'", say "90% sure 'a', 10% uncertain". Makes model less overconfident.

**Example:**
- True label: 'c' → [0, 0, 1, 0, 0, ...]
- Smoothed: 'c' → [0.01, 0.01, 0.9, 0.01, 0.01, ...]

### Teacher Forcing

**What is it?**
During training, model sometimes uses:
- **True previous character** (teacher forcing)
- **Its own prediction** (student mode)

**Schedule:**
```python
Epoch 1: 100% teacher forcing (always use true character)
Epoch 50: ~60% teacher forcing (60% true, 40% own prediction)
Epoch 150: 50% teacher forcing (50% true, 50% own prediction)
```

**Why?**
- Early training: Model is bad, needs guidance → High teacher forcing
- Late training: Model must be independent → Lower teacher forcing

**Example:**
```
True sequence: "hello"
Predicting 'e' (2nd character):

Teacher forcing ON: Use 'h' (true 1st char) → Model learns "after h comes e"
Teacher forcing OFF: Use 'x' (model's bad guess) → Model learns from mistakes
```

### Training Loop (One Epoch)

```python
For each batch:
    1. Load images and targets
    2. Forward pass (with teacher forcing ratio)
    3. Calculate loss
    4. Backward pass (compute gradients)
    5. Clip gradients (max norm 5.0) - prevents exploding gradients
    6. Update weights
    7. Update EMA shadow weights
    8. Update progress bar
```

**Gradient Clipping Example:**
```python
# Before clipping:
gradient_values = [0.1, 0.2, 5000.0, 0.15, 0.3]  # One huge value!

# After clipping:
gradient_values = [0.1, 0.2, 5.0, 0.15, 0.3]  # Capped at 5.0
```

### Validation Loop

**Purpose:** Check how well model performs on unseen data.

```python
Every epoch:
    1. Run model on validation set (no gradients)
    2. Calculate validation loss
    3. Decode predictions
    4. Compute WER (Word Error Rate)
    5. Compute CER (Character Error Rate)
    6. If improved: Save model checkpoint
    7. If no improvement for 30 epochs: Stop training (early stopping)
```

### Early Stopping

**How it works:**
```python
patience_counter = 0
best_WER = 100%

If new_WER < best_WER - 0.001:
    best_WER = new_WER
    patience_counter = 0  # Reset
else:
    patience_counter += 1  # No improvement
    
If patience_counter >= 30:
    STOP TRAINING  # Model isn't improving anymore
```

**Why?**
Prevents overfitting - stops when model starts memorizing training data instead of learning patterns.

---

## Evaluation & Metrics

### Word Error Rate (WER)

**Definition:** Percentage of words predicted incorrectly.

**Formula:**
```python
WER = (Number of wrong words) / (Total words)
```

**Example:**
```
Predictions:  ["hello", "world", "foo", "bar"]
Ground Truth: ["hello", "world", "how", "bar"]

Wrong words: "foo" (should be "how")
WER = 1/4 = 25%
```

### Character Error Rate (CER)

**Definition:** Percentage of characters that need to be changed (edit distance).

**Formula:**
```python
CER = (Total edit distance) / (Total characters)
```

**Example:**
```
Prediction:   "helo"
Ground Truth: "hello"

Edit distance: 1 (insert 'l')
CER = 1/5 = 20%
```

**Edit Operations:**
- **Substitution:** Replace one character with another ('a' → 'b')
- **Insertion:** Add a character ('helo' → 'hello')
- **Deletion:** Remove a character ('hello' → 'helo')

### Levenshtein Distance

**What is it?** Minimum number of edits to change one string to another.

**Example Calculation:**
```
String 1: "kitten"
String 2: "sitting"

k → s (substitute)  = 1
i → i (match)       = 0
t → t (match)       = 0  
t → t (match)       = 0
e → i (substitute)  = 1
n → n (match)       = 0
  → g (insert)      = 1

Total distance: 3
```

### Beam Search Decoding

**What is it?**
Instead of taking the most probable character at each step (greedy), beam search keeps top-K possibilities.

**Parameters:**
```python
BEAM_WIDTH = 5  # Keep top 5 candidate sequences
```

**Example (BEAM_WIDTH=3):**
```
Step 1:
<SOS> → 'h' (prob 0.9)  
<SOS> → 'b' (prob 0.05)
<SOS> → 'k' (prob 0.03)

Step 2: Expand each beam
'h' → 'he' (0.9 × 0.85 = 0.765)
'h' → 'ha' (0.9 × 0.10 = 0.090)
'b' → 'ba' (0.05 × 0.80 = 0.040)
...

Keep top 3:
1. 'he' (0.765)
2. 'ha' (0.090)  
3. 'ba' (0.040)

Continue until all beams produce <EOS>
Best sequence: "hello" (highest total probability)
```

**Why Better than Greedy?**
Greedy might choose 'h' → 'h' → 'o' → 'v' = "hov"
Beam search explores 'h' → 'e' → 'l' → 'l' → 'o' = "hello" ✓

---

## Anti-Overfitting Techniques

### What is Overfitting?

**Overfitting** = Model memorizes training data instead of learning patterns.

**Signs:**
- Training loss keeps decreasing
- Validation loss starts increasing
- Model does great on training data but bad on new data

**Visual:**
```
Loss
^
|  ╱Train (keeps improving)
| ╱
|╱___Validation (stops improving, gets worse)
+─────────────────> Epochs
     Overfitting starts here
```

### Techniques Used

#### 1. Dropout (30%)

**What:** Randomly "turn off" 30% of neurons during training.

**Example:**
```
Normal forward pass:
Input → [neuron1, neuron2, neuron3, neuron4] → Output

With dropout:
Input → [neuron1, OFF, neuron3, OFF] → Output
```

**Why it helps:** Forces model to not rely on specific neurons, learns more robust features.

#### 2. Weight Decay (0.0001)

**What:** Add penalty for large weights.

**Formula:**
```python
loss = prediction_loss + 0.0001 × sum(weight²)
```

**Why it helps:** Keeps weights small, prevents model from making overly confident decisions based on noise.

#### 3. Label Smoothing (0.1)

**What:** Make labels "softer" (explained in Training section).

**Why it helps:** Prevents overconfidence, makes model generalize better.

#### 4. Light Augmentation

**What:** Apply random transformations to training images:
- Rotation: ±5 degrees
- Blur: Small Gaussian blur
- Brightness: ±15%
- Cutout: 15% chance of random black rectangle
- Noise: 15% chance of Gaussian noise

**Why it helps:** Model learns to recognize handwriting under various conditions.

#### 5. Stochastic Depth (DropPath 10%)

**What:** Randomly skip entire residual blocks during training.

**Example:**
```
Normal: Input → Block1 → Block2 → Block3 → Output

With DropPath:
Input → Block1 → SKIP → Block3 → Output
```

**Why it helps:** Similar to dropout but at block level, prevents co-adaptation of blocks.

#### 6. Exponential Moving Average (EMA)

Already explained in Core Components - keeps smoothed weights.

#### 7. Stochastic Weight Averaging (SWA)

Already explained in Core Components - averages weights over epochs.

#### 8. Gradient Clipping

**What:** Cap gradient values at maximum of 5.0.

**Why it helps:** Prevents sudden large updates that destabilize training.

#### 9. Early Stopping (Patience=30)

**What:** Stop training if validation doesn't improve for 30 epochs.

**Why it helps:** Prevents continued training after model starts overfitting.

#### 10. Attention Masking

**What:** Tell model which parts of input are real vs padding.

**Example:**
```
Image width: 150 pixels (after CNN: 37 features)
Batch max: 256 pixels (after CNN: 64 features)

Mask: [True×37, False×27]  # First 37 are real, last 27 are padding
```

**Why it helps:** Model doesn't waste attention on empty padding regions.

---

## Usage Examples

### 1. Training the Model

```python
# Run the script
python model_monolithic.py

# What happens:
# 1. Loads dataset from CSV
# 2. Creates train/val/test splits (70/15/15)
# 3. Builds vocabulary from characters
# 4. Creates Seq2Seq model
# 5. Trains for up to 150 epochs (or until early stopping)
# 6. Saves:
#    - Best model checkpoint
#    - SWA model
#    - EMA model
#    - Training plots
#    - Sample predictions
```

### 2. Understanding Output

**During Training:**
```
Epoch 1/150
Teacher Forcing: 1.000 | LR: 0.001000
Epoch 1 [Train]: 100%|████| 1250/1250 [08:32<00:00,  2.44it/s, loss=2.3421]
[Validation]: 100%|████| 156/156 [01:15<00:00,  2.07it/s]
Train Loss: 2.3421 | Val Loss: 2.1234
WER: 85.32% | CER: 45.67%
Sample: GT='hello' | Pred='hrllo'
✓ NEW BEST MODEL (WER: 85.32%)
```

**What it means:**
- **Teacher Forcing:** Still using 100% of true characters
- **LR:** Current learning rate
- **Train Loss:** How wrong on training data (lower = better)
- **Val Loss:** How wrong on validation data (lower = better)
- **WER:** 85% of words are wrong (high at start is normal!)
- **CER:** 46% of characters need correction
- **Sample:** Shows actual vs predicted text

**After 50 Epochs (Improvements):**
```
Epoch 50/150
Teacher Forcing: 0.605 | LR: 0.000243
Train Loss: 0.2341 | Val Loss: 0.3122
WER: 12.45% | CER: 5.23%
Sample: GT='wonderful' | Pred='wonderful'
✓ NEW BEST MODEL (WER: 12.45%)
```

**What changed:**
- Teacher forcing decreased (model more independent)
- Learning rate decreased (fine-tuning)
- Much lower error rates!
- Predictions match ground truth

### 3. Final Results

```
================================================================================
9. Final Evaluation on Test Set
================================================================================

Evaluating Best Checkpoint...
Test WER: 10.23% | Test CER: 4.12%

Evaluating SWA Model...
Test WER: 9.87% | Test CER: 3.98%

Evaluating EMA Model...
Test WER: 9.95% | Test CER: 4.05%

✨ Best model: SWA Model (WER: 9.87%)
```

**What this means:**
- **Best Checkpoint:** The single best epoch (based on validation)
- **SWA Model:** Average of last 50 epochs
- **EMA Model:** Smoothed weights throughout training
- **Test WER 9.87%:** On completely new data, 90.13% of words are correct!
- **Test CER 3.98%:** Only ~4% of characters need correction

### 4. Generated Visualizations

**Training Curves** (`plots_anti_overfit/training_curves.png`):
- Shows train vs validation loss over time
- WER and CER trends
- Learning rate schedule

**Overfitting Gap** (`plots_anti_overfit/overfitting_gap.png`):
- Shows gap between train and validation loss
- Highlights if/when overfitting started

**Attention Maps** (`plots_anti_overfit/attention_maps.png`):
- Heatmaps showing where model looks for each character
- Example: For "hello", attention focuses left for 'h', moves right for 'o'

**Sample Predictions** (`metrics_anti_overfit/sample_predictions.txt`):
```
Sample Predictions Report
============================================================

Accuracy: 45/50 (90.0%)

1. ✓
   GT:   'hello'
   Pred: 'hello'
   CER:  0.00%

2. ✗
   GT:   'world'
   Pred: 'wor1d'
   CER:  20.00%
...
```

**Character Errors** (`metrics_anti_overfit/character_errors.txt`):
```
Character-Level Error Analysis
============================================================
Analyzed 500 samples

Top 20 Substitution Errors (GT -> Pred):
----------------------------------------
  'l' -> '1': 23    (confuses lowercase L with number 1)
  'O' -> '0': 18    (confuses capital O with zero)
  'i' -> 'l': 15    (confuses i with l)
  ...
```

### 5. Loading and Using Trained Model

```python
import torch
from model_monolithic import Seq2SeqAttention, LabelEncoder

# Load vocabulary
encoder = LabelEncoder()
encoder.build_vocab(all_texts)  # Build from your dataset

# Create model
model = Seq2SeqAttention(
    num_classes=encoder.num_classes(),
    encoder_hidden=256,
    decoder_hidden=256,
    attention_hidden=128,
    dropout=0.3
).to('cuda')

# Load trained weights
model.load_state_dict(torch.load('checkpoints_anti_overfit/best_model.pth'))
model.eval()

# Predict on new image
image = load_and_preprocess_image('new_handwriting.png')
with torch.no_grad():
    outputs, attention = model(image.unsqueeze(0).cuda())
    prediction = outputs.argmax(dim=-1)
    text = encoder.decode(prediction[0].cpu().numpy())
    print(f"Recognized text: {text}")
```

### 6. Interpreting Attention Weights

```python
# After getting attention weights from model:
attention_weights = attention[0].cpu().numpy()  # [output_len, input_len]

# attention_weights[i, j] tells you:
# "How much did the model look at input position j when producing output character i"

# Example for word "cat":
# Predicting 'c': attention might be [0.8, 0.1, 0.05, 0.05] - focused on left
# Predicting 'a': attention might be [0.1, 0.7, 0.15, 0.05] - focused on middle
# Predicting 't': attention might be [0.05, 0.1, 0.1, 0.75] - focused on right
```

---

## Summary of Key Concepts

### Model Flow (Simple Version)
```
Handwritten Image
        ↓
    CNN Encoder (extracts visual features)
        ↓
    LSTM Encoder (understands sequence context)
        ↓
    Attention Decoder (generates text character-by-character)
        ↓
    Predicted Text
```

### Training Flow (Simple Version)
```
1. Load batch of images + text
2. Forward pass → Get predictions
3. Compare predictions with true text → Calculate loss
4. Backward pass → Compute gradients
5. Update weights → Model learns
6. Repeat for all batches (1 epoch)
7. Validate on unseen data
8. If improved → Save checkpoint
9. Repeat for 150 epochs or until early stopping
```

### Best Practices Learned

1. ✅ **Use a local drive** - not a synced/network folder (much faster)
2. ✅ **Batch size 32** - Good balance for 6GB GPU
3. ✅ **Multiple anti-overfit techniques** - Don't rely on just one
4. ✅ **Monitor both train and val loss** - Catch overfitting early
5. ✅ **Save multiple model versions** - Best, SWA, EMA
6. ✅ **Light augmentation** - Heavy augmentation hurt seq2seq performance
7. ✅ **Patience** - Model needs time to learn (often best results after 100+ epochs)
8. ✅ **Teacher forcing decay** - Start high, gradually decrease
9. ✅ **Layer-wise LR** - Different parts of model need different learning rates
10. ✅ **Attention masking** - Don't waste computation on padding

---

## Troubleshooting Common Issues

### Issue 1: Out of Memory (OOM)
**Solution:** Reduce batch size from 32 to 16 or 8

### Issue 2: Training Loss Not Decreasing
**Causes:**
- Learning rate too high → Try 0.0005 instead of 0.001
- Bad initialization → Check model weights
- Data issues → Verify images load correctly

### Issue 3: Validation Loss Increases While Training Loss Decreases
**Cause:** Overfitting!
**Solutions:**
- Increase dropout from 0.3 to 0.4 or 0.5
- More augmentation
- Earlier early stopping (reduce patience to 20)

### Issue 4: Model Predicts Same Character Repeatedly
**Cause:** Decoder stuck in loop
**Solutions:**
- Check attention mechanism is working
- Ensure teacher forcing is enabled early in training
- Verify target sequences have EOS tokens

### Issue 5: Very Slow Training
**Causes:**
- Running on CPU instead of GPU
- NUM_WORKERS > 0 on Windows (set to 0)
- Images on slow drive (move to local SSD)
- Batch size too small

---

## Glossary

**Terms Explained:**

- **Epoch:** One complete pass through the entire dataset
- **Batch:** Group of samples processed together (here: 32 images)
- **Learning Rate:** How big of steps the model takes when learning
- **Dropout:** Randomly disabling connections to prevent overfitting
- **Attention:** Mechanism that lets model "focus" on different parts of input
- **Teacher Forcing:** Using true previous character instead of prediction
- **Beam Search:** Exploring multiple possible sequences instead of just one
- **WER (Word Error Rate):** Percentage of words predicted incorrectly
- **CER (Character Error Rate):** Percentage of characters that need correction
- **Gradient:** Direction and magnitude of weight updates
- **Overfitting:** When model memorizes training data instead of learning patterns
- **Validation:** Testing on data not used for training
- **Checkpoint:** Saved model weights at a specific point in training
- **SWA:** Averaging model weights over last epochs
- **EMA:** Smoothed version of model weights
- **Convergence:** When model stops improving (reached optimal point)

---

## Additional Resources

- **IAM Handwriting Database:** http://www.fki.inf.unibe.ch/databases/iam-handwriting-database
- **PyTorch Documentation:** https://pytorch.org/docs/
- **Bahdanau Attention Paper:** "Neural Machine Translation by Jointly Learning to Align and Translate"
- **Seq2Seq Paper:** "Sequence to Sequence Learning with Neural Networks"

---

*This documentation covers all major aspects of the model. For specific implementation details, refer to the source code with inline comments.*
