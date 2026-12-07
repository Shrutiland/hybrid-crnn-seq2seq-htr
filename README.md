# Hybrid CRNN with Seq2Seq Attention for Handwriting Recognition

Code accompanying the paper **"Hybrid CRNN with Seq2Seq Attention Mechanism for Handwriting Recognition"**
(KEC Conference 2026, *International Journal on Engineering Technology*, Vol. 3 No. 2, pp. 1-14).

- Paper: https://www.nepjol.info/index.php/injet/article/view/95148
- DOI: https://doi.org/10.3126/injet.v3i2.95148 (CC BY 4.0)

## Overview

An attention-based CRNN for offline handwritten **word** recognition on the IAM dataset:

- **Encoder:** VGG-style CNN with residual blocks and stochastic depth (DropPath), followed by a 2-layer BiLSTM (256 units per direction).
- **Decoder:** Bahdanau attention (with attention masking for variable-width images) and a unidirectional LSTM with softmax output.
- **Regularization:** dropout, weight decay, label smoothing, DropPath, EMA, SWA, adaptive teacher forcing decay, cosine annealing with warmup, layer-wise learning-rate decay, light augmentation.

Reported results: **WER 13.59%, CER 4.28%** (EMA checkpoint).

### Evaluation protocol

After cleaning, 101,544 IAM word images were randomly split 70/15/15 (seed 42) into
71,081 train, 15,232 validation and 15,231 test samples (see `src/model_monolithic.py`).
The reported test results are on this random held-out split. This is **not** the official
IAM writer-independent split, so these numbers are not directly comparable to results
reported on that split.

## Repository layout

```
paper/            Published paper (CC BY 4.0)
src/
  model_monolithic.py   Full training + evaluation code for the paper's Seq2Seq attention model
  htr_model.py          Inference-only copy of the model classes (keep in sync with the file above)
  baselines_ctc/        CTC-based CRNN baselines / earlier experiments
preprocessing/    Word and character image preprocessing scripts
docs/             Model and training documentation
demo/             Air-writing note-taking web app (see below)
```

## Setup

```bash
pip install -r requirements.txt
```

## Data

The **IAM Handwriting Database is not included** (it has its own license). Register and download
it from the official source: https://fki.tic.heia-fr.ch/databases/iam-handwriting-database

Prepare a folder containing:

```
words.csv                      # columns: filename, transcription
processed_word_dataset/...     # grayscale (binarized) word images
```

(`preprocessing/word_preprocess.py` converts raw word images.)

## Training

```bash
export HTR_DATA_DIR=/path/to/data         # contains words.csv and processed_word_dataset/
export HTR_OUTPUT_DIR=/path/to/outputs    # checkpoints, plots, metrics
python src/model_monolithic.py
```

On Windows PowerShell use `$env:HTR_DATA_DIR = "C:\path\to\data"`.

The CTC baselines in `src/baselines_ctc/` read `HTR_DATA_DIR` the same way.

## Pretrained weights

Weights are not stored in git. If released, they will be linked from GitHub Releases.

## Demo: air-writing note-taking app (AirBender)

`demo/` contains the web app from the earlier **AirBender** minor project
(FastAPI backend + browser UI with MediaPipe hand tracking, SQLite notes storage) that uses the
trained model for real-time air-writing recognition. It is a demonstration, not part of the
paper's experiments. CORS is open (`*`) for local use; do not expose it publicly as-is.

```bash
# place the trained EMA weights at demo/model/ema_model.pth
cd demo
uvicorn fastapi_app:app --reload     # open http://localhost:8000
python air_writer_fastapi.py         # optional desktop webcam client
```

## Authors

Bhagwan Prasai, Avishek Gautam, Shruti Sapkota, Biniv Maharjan, Nirajan Acharya (supervisor)
Department of Computer and Electronics Engineering, Kantipur Engineering College, Lalitpur, Nepal.

The demo application grew out of the AirBender minor project (March 2026) by
Agrim Karki, Avishek Gautam, Bhagwan Prasai and Biniv Maharjan, supervised by Er. Aliz Shrestha.

## Citation

```bibtex
@article{prasai2026hybrid,
  title   = {Hybrid CRNN with Seq2Seq Attention Mechanism for Handwriting Recognition},
  author  = {Prasai, Bhagwan and Gautam, Avishek and Sapkota, Shruti and Maharjan, Biniv and Acharya, Nirajan},
  journal = {International Journal on Engineering Technology},
  volume  = {3},
  number  = {2},
  pages   = {1--14},
  year    = {2026},
  doi     = {10.3126/injet.v3i2.95148}
}
```

## License

Code: MIT (see `LICENSE`). Paper: CC BY 4.0 by the publisher.
