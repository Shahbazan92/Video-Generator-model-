# AI Text-to-Video Studio

Streamlit app: type a prompt, get a short AI video.

## Backends
- **Free - Hugging Face Space (ZeroGPU):** calls a public Space through `gradio_client`.
  No credits needed. Add a free HF token to use your own daily GPU quota.
- **Hugging Face Inference Providers:** fal-ai / replicate / novita. Needs credits.

## Run locally
    pip install -r requirements.txt
    streamlit run app.py

## Deploy on Streamlit Community Cloud
1. Push this folder to GitHub (do NOT commit secrets.toml).
2. share.streamlit.io -> New app -> pick repo, branch, `app.py`.
3. Advanced settings -> Secrets -> `HF_TOKEN = "hf_your_token"`.
4. Deploy.

## Notes
- Free Spaces can be busy, sleeping, or removed. Paste any other text-to-video Space ID via "Custom Space ID...".
- Keep durations short (2-4 s) to save free GPU quota.
