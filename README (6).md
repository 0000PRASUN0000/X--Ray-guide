# 🩻 X-Ray Guide

**AI-assisted chest X-ray analysis with visual explanations and a plain-language guide.**

Upload a chest X-ray and X-Ray Guide will:
1. **Check** that the image really looks like a chest X-ray (rejects photos and blank images)
2. **Classify** it (e.g. Normal / Pneumonia, or Normal / COVID / Viral Pneumonia / Lung Opacity) with a fine-tuned CNN
3. **Explain** the decision with a **Grad-CAM heatmap** and a text description of the region ("focal right lower zone")
4. **Guide** the user with a readable report: what the finding means, common symptoms, next steps, urgency and which specialist to see. Optionally an **LLM** rewrites it in friendly language or in Hindi/Bengali/etc., grounded in a curated knowledge base so it doesn't invent facts.

> ⚠️ Educational project, not a medical device. Results must be confirmed by a qualified doctor.

---

## Architecture

```
            ┌──────────────┐   reject   ┌──────────────────────┐
 X-ray ───► │ X-ray check  │ ─────────► │ "Not a chest X-ray"  │
            └──────┬───────┘            └──────────────────────┘
                   ▼
   CLAHE → Resize 224 → Normalize
                   ▼
   ┌───────────────────────────────┐
   │ DenseNet-121 / ResNet-50 /    │──► softmax probabilities
   │ EfficientNet-B0 (ImageNet TL) │
   └──────────────┬────────────────┘
                  ▼
           Grad-CAM (last conv block) ──► heatmap + "right lower zone"
                  ▼
   Findings JSON ─► Guide layer ─► Template report  (offline)
                                └► LLM report (Ollama/OpenAI, grounded in knowledge base)
                  ▼
        FastAPI (/predict)   +   Streamlit UI
```

## Project structure

```
xray-guide/
├── src/
│   ├── config.py          # hyper-parameters & paths
│   ├── dataset.py         # folder dataset, CLAHE, augmentation, class weights
│   ├── model.py           # model factory, freeze/unfreeze, checkpoint save/load
│   ├── train.py           # training loop (AMP, weighted loss, early stopping, LR scheduler)
│   ├── metrics.py         # accuracy, macro-F1, AUROC, per-class recall
│   ├── evaluate.py        # test-set evaluation + confusion matrix & ROC plots
│   ├── gradcam.py         # Grad-CAM from scratch + region description
│   ├── xray_check.py      # "is this a chest X-ray?" check
│   ├── knowledge_base.py  # curated plain-language notes per finding
│   ├── guide.py           # report generation (template / LLM with fallback)
│   ├── inference.py       # XRayGuide class used by CLI, API, UI
│   └── predict.py         # CLI
├── api/main.py            # FastAPI backend
├── app/streamlit_app.py   # web UI
├── scripts/
│   ├── split_data.py      # prepare train/val/test (patient-level split)
│   └── make_dummy_data.py # synthetic data for smoke tests
├── tests/test_pipeline.py # unit tests (pytest)
├── Dockerfile
└── requirements.txt
```

---

## 1. Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     Linux/WSL/Mac: source .venv/bin/activate

# CPU-only PyTorch (smaller download):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
# or with an NVIDIA GPU, pick the CUDA build from https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```

Quick check that everything works (no dataset needed):
```bash
pytest -q
python scripts/make_dummy_data.py
python -m src.train --data_dir data/dummy --epochs 3 --no_pretrained --arch efficientnet_b0 --num_workers 0
```

## 2. Get a dataset

**Option A: Pneumonia (2 classes, about 5,800 images, about 1.2 GB)**
Kaggle: `paultimothymooney/chest-xray-pneumonia`
```bash
pip install kaggle   # put kaggle.json in ~/.kaggle/
kaggle datasets download -d paultimothymooney/chest-xray-pneumonia -p raw --unzip
python scripts/split_data.py --kaggle_pneumonia raw/chest_xray --out data/chest_xray
```
The official `val/` folder has only 16 images, so the script merges train+val and re-splits 85/15
**by patient** (all images of `person123_*` stay in the same split), so no patient leaks between splits.

**Option B: COVID-19 Radiography (4 classes, about 21k images)**
Kaggle: `tawsifurrahman/covid19-radiography-database`
```bash
kaggle datasets download -d tawsifurrahman/covid19-radiography-database -p raw --unzip
python scripts/split_data.py --class_folders "raw/COVID-19_Radiography_Dataset" --out data/chest_xray --max_per_class 3000
```

## 3. Train

```bash
# GPU (e.g. RTX 3050, 4 GB): DenseNet-121, the CheXNet backbone
python -m src.train --arch densenet121 --epochs 15 --batch_size 16

# CPU-only laptop: lighter model
python -m src.train --arch efficientnet_b0 --epochs 8 --batch_size 16 --image_size 192
```
What the training does:
- **Transfer learning**: ImageNet weights. Epoch 1 trains only the new head; after that the whole network is fine-tuned
- **Class-weighted cross-entropy + label smoothing** to handle imbalance (Pneumonia:Normal ≈ 3:1)
- **Mixed precision (AMP)** on GPU, **AdamW**, **ReduceLROnPlateau**, **early stopping**
- Best model chosen on **validation macro-F1**, not accuracy, so a missed minority class can't hide

Free GPU alternative: upload the folder to **Google Colab / Kaggle Notebooks** and run the same commands.

## 4. Evaluate

```bash
python -m src.evaluate --data_dir data/chest_xray --split test
```
Prints accuracy, macro-F1, AUROC and per-class precision/recall, and saves
`outputs/confusion_matrix.png`, `outputs/roc_curve.png` and `outputs/test_metrics.json`.
**Put your own numbers from this step in your resume.**

## 5. Use it

```bash
# CLI
python -m src.predict path/to/xray.jpeg

# API -> http://localhost:8000/docs
uvicorn api.main:app --reload

# Web UI -> http://localhost:8501
streamlit run app/streamlit_app.py
```

**Optional LLM reports (free, local) with Ollama:**
```bash
ollama pull llama3.2
export LLM_BASE_URL=http://localhost:11434/v1  LLM_MODEL=llama3.2     # Windows: set ...
python -m src.predict xray.jpeg --llm --language Hindi
```
Any OpenAI-compatible API works (set `LLM_API_KEY` too). If the LLM is unreachable, the app
falls back to the template report automatically.

**Docker:**
```bash
docker build -t xray-guide .
docker run -p 8000:8000 xray-guide
```

---

## Key design decisions (interview talking points)

| Decision | Why |
|---|---|
| DenseNet-121 | Used by CheXNet (Stanford); dense connections reuse features and need fewer parameters |
| CLAHE preprocessing | Brings out local contrast in lung texture; X-ray exposure varies between machines |
| No horizontal flip | The heart is on the left; flipping makes anatomically impossible images |
| Patient-level split | Images of one patient in both train and test inflate scores (data leakage) |
| Weighted loss | The dataset is imbalanced; without weights the model over-predicts the majority class |
| Macro-F1 / AUROC, recall | Accuracy hides missed disease; in medicine a false negative costs more than a false positive |
| Grad-CAM | Shows clinicians *why*, and exposes shortcut learning (e.g. focusing on text markers) |
| X-ray check | A classifier outputs a confident label even for a cat photo; rejecting those is basic safety |
| Knowledge-grounded LLM | The LLM only rephrases curated facts plus model findings, which reduces hallucination; template fallback keeps it working offline |

## Limitations
- Trained on public datasets (mostly from one region/hospital), so it may not generalise to other X-ray machines
- The Kaggle pneumonia data is from paediatric patients (ages 1-5)
- The X-ray check is a heuristic; a small trained binary classifier would be more robust
- Not clinically validated

## Future work
- Multi-label training on NIH ChestX-ray14 / CheXpert (14 findings)
- Report generation with a vision-language model fine-tuned on MIMIC-CXR
- Federated learning across hospitals for privacy
- Probability calibration (temperature scaling) and an uncertainty estimate (MC-dropout)
- ONNX export / quantisation for faster CPU and mobile inference
