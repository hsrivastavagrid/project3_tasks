# Deploying to Hugging Face Spaces

This guide explains how to deploy the LoRA MLOps Studio to Hugging Face Spaces.

## Prerequisites

1. A Hugging Face account (free at https://huggingface.co)
2. A public HF repository or a new Space
3. Git LFS installed (for large model files)

## Step 1: Create a New Space on Hugging Face

1. Go to [Hugging Face Spaces](https://huggingface.co/spaces)
2. Click "Create new Space"
3. Choose:
   - **Owner**: Your username
   - **Space name**: e.g., `lora-mlops-studio`
   - **Space Type**: **Streamlit**
   - **Visibility**: Public or Private
4. Click "Create Space"

## Step 2: Prepare Your Repository

### Option A: Push via Git (Recommended)

```bash
# Clone your HF Space
git clone https://huggingface.co/spaces/YOUR_USERNAME/YOUR_SPACE_NAME
cd YOUR_SPACE_NAME

# Copy your app files
cp -r /path/to/sd-lora/* .

# Add files to git
git add .
git commit -m "Initial commit: LoRA MLOps Studio"
git push
```

### Option B: Upload Files via Web UI

1. Go to your Space's "Files" tab
2. Click "Add file" → "Upload files"
3. Upload `app.py`, `requirements.txt`, and `.streamlit/config.toml`

## Step 3: Configure Requirements

The `requirements.txt` has been updated with all necessary dependencies:

```
torch==2.2.1
torchvision==0.17.1
diffusers==0.27.2
transformers==4.39.3
peft==0.10.0
accelerate==0.29.1
datasets==2.18.0
streamlit==1.33.0
Pillow==10.3.0
torchmetrics==1.1.0
pandas>=2.0.0
matplotlib>=3.7.0
seaborn>=0.13.0
psutil>=5.9.0
scikit-image>=0.21.0
```

## Step 4: Handle Large Model Files

HF Spaces have storage limitations. You have two options:

### Option A: Use HF Model Hub (Recommended)
Models are downloaded on-the-fly from Hugging Face:
- ✅ No storage overhead
- ✅ Automatic caching
- ⚠️ First run will be slower (models downloading)

### Option B: Pre-upload LoRA Weights
If you want faster startup:

```bash
cd your-space-repo
mkdir -p outputs/progressive_lora

# Add your LoRA weights (use Git LFS for large files)
git lfs install
git lfs track "*.safetensors"
cp your-trained-loras/* outputs/progressive_lora/

git add outputs/
git commit -m "Add pre-trained LoRA weights"
git push
```

## Step 5: Configure Secrets (Optional)

If your app needs API keys or sensitive data:

1. Go to your Space's **Settings** → **Repository secrets**
2. Add any required secrets (e.g., `HF_TOKEN`)
3. Access them in your code:
   ```python
   import os
   hf_token = os.getenv("HF_TOKEN", None)
   ```

## Step 6: Update Model Paths (If Needed)

If your app hardcodes paths like `outputs/progressive_lora/`, ensure these match your Space's structure:

- Data files: Use `Path("data/").exists()`
- Outputs: Use `Path("outputs/").mkdir(parents=True, exist_ok=True)`
- Cached models: HF Spaces use `~/.cache/huggingface/` by default ✓

## Step 7: Monitor Deployment

1. Go to your Space's **Logs** tab to see startup messages
2. Check for any import/download errors
3. Wait for the app to finish loading (may take 2-5 minutes on first run)

## Memory & Performance Tips

HF Spaces typically have:
- **CPU Spaces**: Limited (not recommended for this app)
- **GPU Spaces (T4)**: 15GB VRAM, 50GB storage (recommended)
- **GPU Spaces (A40)**: 48GB VRAM, 150GB storage (best)

To optimize for limited resources:

1. **Use `safe_sdxl_mode`** - Automatically enables CPU offloading
2. **Lower default resolution** - Change from 512 to 384 in playground settings
3. **Reduce inference steps** - Lower defaults to 20 instead of 25
4. **Enable model caching** - Already built-in via Streamlit's `@st.cache_resource`

## Troubleshooting

### "Out of Memory" Errors
- Space needs GPU upgrade or fewer simultaneous users
- Reduce inference steps or resolution
- Increase `enable_model_cpu_offload()` use

### Models Not Downloading
- Ensure internet connectivity in Space
- Check HF Hub token is valid (if private models)
- Verify model URLs exist

### App Takes Too Long to Load
- First SDXL load caches models (~8-10 seconds)
- Subsequent loads reuse cached models (<2 seconds)
- This is normal behavior

### Streamlit Session State Issues
- Already handled with `st.session_state` management
- No changes needed for HF Spaces

## Production Best Practices

1. **Use private LoRA weights**: Keep sensitive trained models private in Space settings
2. **Monitor resource usage**: Check Space settings → "Sleep status" if budget-conscious
3. **Test locally first**: Run `streamlit run app.py` locally before pushing
4. **Version control**: Keep requirements.txt specs exact (no `>=` for critical packages)
5. **Disable XSRF protection**: Already done in `config.toml` for Spaces compatibility

## Git Commands for Deployment

```bash
# Initial setup
git clone https://huggingface.co/spaces/YOUR_USERNAME/YOUR_SPACE
cd YOUR_SPACE
cp -r /path/to/sd-lora/* .
git add .
git commit -m "Initial: LoRA MLOps Studio"
git push

# Updates (after making changes locally)
git add .
git commit -m "Update: Fix SDXL generation"
git push

# Monitor logs
# Visit: https://huggingface.co/spaces/YOUR_USERNAME/YOUR_SPACE/logs
```

## Support & Issues

- **HF Spaces Docs**: https://huggingface.co/docs/hub/spaces
- **Streamlit Docs**: https://docs.streamlit.io
- **App Issues**: Check Space logs or local console

---

**Happy deploying!** 🚀
