# 🚀 Deployment Guide — Git, Cloud GPU & Better Models

This guide covers two things:
1. **Checking the code into a public Git repository safely**
2. **Running on a cloud VM with a GPU and upgrading to a better local model**

---

## Part 1 — Checking Code Into a Public Git Repo

### ⚠️ Critical: Exclude Personal & Generated Files

Your `my_documents/` folder contains **sensitive personal data** (CIBIL credit
report, Robinhood financial history). These must **NEVER** be pushed to a public repo.

The included `.gitignore` already excludes them. Here's what gets excluded and why:

| Folder/File | Why excluded |
|-------------|--------------|
| `my_documents/` | 🔴 **Personal data** — credit reports, financial CSVs |
| `*.pdf *.csv *.xlsx *.docx` | 🔴 Safety net for any stray data files |
| `chroma_db/` | Generated — rebuilt by `ingest.py`, can be huge |
| `.env` | May contain secrets/paths — use `.env.example` instead |
| `venv/` | Virtual environment — recreated from `requirements.txt` |
| `__pycache__/` | Python bytecode — auto-generated |

### What SHOULD be committed
```
✅ *.py files (config, ingest, ui, assistant, portfolio, diagnose)
✅ requirements.txt
✅ .env.example         (template — no real data)
✅ .gitignore
✅ README.md, ARCHITECTURE.md, DEPLOYMENT.md
```

### Steps to Initialize the Repo
```bash
cd local-personal-assistant

# Initialize git
git init

# Verify NOTHING sensitive is staged (CRITICAL!)
git add .
git status          # ← review carefully — no .pdf/.csv/my_documents should appear

# If anything sensitive shows up, STOP and fix .gitignore first.

git commit -m "Initial commit: local RAG personal assistant"

# Create a repo on GitHub, then:
git remote add origin https://github.com/<your-username>/<repo-name>.git
git branch -M main
git push -u origin main
```

### ✅ Double-Check Before Pushing
```bash
# This should return NOTHING. If it lists files, they'd be exposed publicly!
git ls-files | grep -iE "\.(pdf|csv|xlsx|docx)$|my_documents|\.env$"
```

> 💡 If you already committed sensitive files by accident, removing them from history
> is hard. Easiest fix: delete the repo, fix `.gitignore`, and start fresh before anyone clones it.

---

## Part 2 — Running on a Cloud VM with a GPU

A GPU transforms this project. On your current CPU, prompt processing is ~10 tokens/sec.
On a modern GPU it's **1,000+ tokens/sec** — so you can run much larger, smarter models.

### Step 1 — Pick a Cloud GPU Provider

| Provider | Good for | Notes |
|----------|----------|-------|
| **RunPod** | Cheapest hourly GPUs | ~$0.20–0.80/hr, great for testing |
| **Vast.ai** | Cheapest spot GPUs | Marketplace pricing |
| **Lambda Labs** | Simple ML VMs | Clean Ubuntu + CUDA preinstalled |
| **Google Cloud (GCP)** | Production | T4/L4/A100 GPUs, $300 free credit |
| **AWS EC2** | Production | `g5.xlarge` (A10G) is a sweet spot |
| **Azure** | Production | NC/ND series |

### Step 2 — Choose GPU by Model Size

| GPU | VRAM | Recommended Model | Quality |
|-----|------|-------------------|---------|
| T4 / RTX 3060 | 12–16 GB | `qwen2.5:7b`, `llama3.1:8b` | Good |
| L4 / RTX 4090 | 24 GB | `qwen2.5:32b`, `gemma2:27b` | Great |
| A100 40GB | 40 GB | `llama3.3:70b` (quantized) | Excellent |
| A100/H100 80GB | 80 GB | `llama3.3:70b` (full), `qwen2.5:72b` | Best |

### Step 3 — Set Up the VM (Ubuntu example)

```bash
# 1. SSH into your cloud VM
ssh user@<vm-ip>

# 2. Install Ollama (auto-detects GPU/CUDA)
curl -fsSL https://ollama.com/install.sh | sh

# 3. Verify GPU is detected
nvidia-smi                  # should show your GPU
ollama serve &              # start server in background

# 4. Install Python + project deps
sudo apt update && sudo apt install -y python3-venv git
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Step 4 — Pull a Better Model

```bash
# Pick based on your GPU VRAM (see table above)
ollama pull qwen2.5:7b           # 16GB GPU
# or
ollama pull qwen2.5:32b          # 24GB GPU
# or
ollama pull llama3.3:70b         # 48GB+ GPU

# Optionally a stronger embedding model for better RAG
ollama pull mxbai-embed-large    # higher quality than nomic-embed-text
```

### Step 5 — Point the App at the New Model

Edit `.env`:
```ini
LLM_MODEL=qwen2.5:32b            # your new model
EMBED_MODEL=mxbai-embed-large    # optional upgrade
```

> ⚠️ **If you change the embedding model, you MUST re-ingest** — old vectors were
> created with the old embedder and won't be compatible:
> ```bash
> python ingest.py
> ```

### Step 6 — Run the UI and Access It

```bash
# Run Streamlit, bind to all interfaces so you can reach it
streamlit run ui.py --server.address 0.0.0.0 --server.port 8501
```

**Access options (pick one — do NOT expose port 8501 publicly):**

```bash
# RECOMMENDED: SSH tunnel from your laptop (secure, nothing exposed)
ssh -L 8501:localhost:8501 user@<vm-ip>
# then open http://localhost:8501 in your local browser
```

---

## Part 3 — Tuning for a Better Model

Once on a capable GPU, you can relax the CPU-era compromises:

### In `ui.py`
```python
# With a fast GPU, lower the timeout — responses are quick
REQUEST_TIMEOUT = 120.0          # was 300 for slow CPU

# Bigger models read big contexts easily — re-enable whole-document analysis
# (the pandas-summary approach still works and is more accurate for math)
```

### Whole-document RAG becomes viable
On your laptop, sending a full document timed out (~5 min). On a GPU it's seconds —
so you could feed entire PDFs/CSVs to the model directly instead of relying only on
the pandas summary. The pandas approach is still recommended for exact math, though.

### Better models = better number reasoning
The 1B model misread financial figures. A 7B+ model interprets pre-computed summaries
correctly, so the "Analyze entire document" mode can route through the LLM again for
nicer natural-language explanations.

---

## 📊 Performance Comparison

| Setup | Prompt Speed | Usable Model | Whole-doc analysis |
|-------|--------------|--------------|--------------------|
| Your laptop (i7-7500U, no GPU) | ~10 tok/s | llama3.2:1b | ❌ too slow |
| T4 GPU (16GB) | ~1,000 tok/s | qwen2.5:7b | ✅ fast |
| A100 (40GB) | ~3,000 tok/s | llama3.3:70b | ✅ instant |

---

## 🔒 Cloud Security Checklist

- [ ] **Never** open port 8501 to `0.0.0.0` on a public IP without auth — use an SSH tunnel.
- [ ] Don't upload personal documents to a shared/rented VM you don't fully trust.
- [ ] Stop/terminate the VM when done — GPU instances bill by the hour.
- [ ] Keep `.env` and `my_documents/` out of git (already handled by `.gitignore`).
- [ ] If using a spot/community GPU (Vast.ai), assume the host could see your data — avoid sensitive files there.
```
