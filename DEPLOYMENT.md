# 📋 Complete Deployment Guide — SpamScan

## Step 1 — Install dependencies

```bash
pip install -r requirements.txt
```

---

## Step 2 — Fine-tune the model

```bash
python finetune.py
```

What happens:
- Downloads `ucirvine/sms_spam` from HuggingFace (5,574 SMS samples)
- Tokenizes with `distilbert-base-uncased` tokenizer
- Fine-tunes for 3 epochs (GPU ~5 min / CPU ~25 min)
- Saves weights to `./spam-classifier/`
- Expected metrics: accuracy ≈ 98%, F1 ≈ 0.97

---

## Step 3 — Test locally

```bash
python app.py
# Visit http://localhost:7860
```

Test via curl:
```bash
curl -X POST http://localhost:7860/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Congratulations! Click to claim your prize!"}'
```

---

## Step 4 — Push model to HuggingFace Hub

```bash
# Login (get token from https://huggingface.co/settings/tokens)
huggingface-cli login

# Edit HF_REPO_ID in finetune.py, then:
python -c "
from transformers import AutoModelForSequenceClassification, AutoTokenizer
model = AutoModelForSequenceClassification.from_pretrained('./spam-classifier')
tok   = AutoTokenizer.from_pretrained('./spam-classifier')
model.push_to_hub('YOUR_USERNAME/spam-email-classifier')
tok.push_to_hub('YOUR_USERNAME/spam-email-classifier')
print('Done!')
"
```

---

## Step 5 — Deploy to HuggingFace Spaces

1. Go to https://huggingface.co/new-space
2. Choose **Docker** as the SDK
3. Name it `spamscan` (or anything you like)
4. Update `YOUR_USERNAME` in `Dockerfile` and `app.py`
5. Push the repo:

```bash
git init
git add .
git commit -m "Initial SpamScan deployment"

# Add HF Spaces remote
git remote add space https://huggingface.co/spaces/YOUR_USERNAME/spamscan

# Push (will trigger a Docker build)
git push space main
```

6. Your app will be live at:
   `https://YOUR_USERNAME-spamscan.hf.space`

---

## File Structure

```
spam-detector/
├── finetune.py          # Fine-tuning script (run once)
├── app.py               # Flask API server
├── requirements.txt     # Python dependencies
├── Dockerfile           # For HF Spaces deployment
├── README.md            # HF Spaces config + docs
├── DEPLOYMENT.md        # This file
└── templates/
    └── index.html       # Frontend UI
```

---

## API Reference

| Endpoint | Method | Body | Response |
|---|---|---|---|
| `/` | GET | — | HTML frontend |
| `/health` | GET | — | `{"status":"ok"}` |
| `/predict` | POST | `{"text":"..."}` | `{"label":"spam","confidence":0.99,"is_spam":true}` |

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` |
| Model not found | Run `python finetune.py` first |
| Port 7860 in use | `export PORT=8080 && python app.py` |
| HF push fails | Check token has `write` permission |
