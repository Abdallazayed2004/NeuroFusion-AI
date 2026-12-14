# Deployment Guide (Local, Docker, and Streamlit Community Cloud)

## 1. Local Execution

```bash
pip install -r requirements.txt
python scripts/prepare_data.py
python scripts/train.py --models unet transunet neurofusion
python scripts/evaluate.py --models unet transunet neurofusion
python scripts/compare_models.py --models unet transunet neurofusion
streamlit run app/Home.py
```

## 2. Docker Deployment

### CPU Container
```bash
docker compose up --build
```
The dashboard is served at `http://localhost:8501`.

### GPU-Enabled Execution
Install NVIDIA Container Toolkit and run with `--gpus all` using a PyTorch CUDA base image:
```bash
docker run --gpus all -p 8501:8501 -v $(pwd)/artifacts:/app/artifacts neurofusion-ai
```

## 3. Streamlit Community Cloud Deployment

1. Push the repository to GitHub (`.gitignore` excludes `data/` and large `.pt` checkpoints so the repo stays lightweight).
2. Host trained checkpoints (`unet_best.pt`, `transunet_best.pt`, `neurofusion_best.pt`) on **Hugging Face Hub** (or direct release URLs).
3. On [share.streamlit.io](https://share.streamlit.io), create a new app pointing to `app/Home.py`.
4. Configure Streamlit **Secrets** (never commit tokens):
   ```toml
   NEUROFUSION_HF_REPO_ID = "your-username/neurofusion-lgg-checkpoints"
   HF_TOKEN = "hf_..." # only needed if the HF repo is private
   ```
   Or provide direct URLs via `NEUROFUSION_UNET_URL`, `NEUROFUSION_TRANSUNET_URL`, `NEUROFUSION_NEUROFUSION_URL`.
5. Keep `artifacts/metrics/*.json` and `artifacts/figures/*.png` committed (or synced) so Model Comparison and Research Results render immediately on startup.
