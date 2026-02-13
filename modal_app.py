"""
LatentSync Modal Deployment

Deploy lip-sync inference on Modal with GPU support.

Usage:
    1. Install Modal: pip install modal
    2. Setup Modal: modal setup
    3. Deploy: modal deploy modal_app.py
    4. Download models (first time): modal run modal_app.py::download_models
    5. Run inference: modal run modal_app.py --video-path video.mp4 --audio-path audio.wav
"""

import modal
from pathlib import Path

# Create Modal app
app = modal.App("latentsync")

# Create persistent volume for checkpoints
volume = modal.Volume.from_name("latentsync-checkpoints", create_if_missing=True)
CHECKPOINT_DIR = "/checkpoints"

# Define the container image with all dependencies
image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install(
        "git",
        "ffmpeg",
        "libgl1-mesa-glx",
        "libglib2.0-0",
        "libsm6",
        "libxext6",
        "libxrender-dev",
        "wget",
        "curl",
    )
    # Install PyTorch with CUDA support
    .pip_install(
        "torch==2.1.0",
        "torchvision==0.16.0",
        "torchaudio==2.1.0",
        extra_index_url="https://download.pytorch.org/whl/cu121",
    )
    # Install all dependencies in one go with pinned numpy
    .run_commands(
        # Pin numpy to 1.x to avoid binary incompatibility
        "pip install 'numpy<2.0.0'",
        # Install scikit-image and insightface
        "pip install scikit-image==0.21.0 insightface==0.7.3",
        # Install onnxruntime compatible with numpy 1.x
        "pip install onnxruntime-gpu==1.16.3",
    )
    # Install main dependencies (without numpy, it's already installed)
    .pip_install(
        "diffusers==0.24.0",
        "transformers==4.36.0",
        "accelerate==0.26.1",
        "einops==0.7.0",
        "omegaconf==2.3.0",
        "opencv-python==4.9.0.80",
        "decord==0.6.0",
        "python_speech_features==0.6",
        "librosa==0.10.1",
        "scenedetect==0.6.1",
        "ffmpeg-python==0.2.0",
        "imageio==2.31.1",
        "imageio-ffmpeg==0.5.1",
        "lpips==0.1.4",
        "face-alignment==1.4.1",
        "huggingface-hub==0.20.3",
        "kornia==0.7.0",
        "DeepCache==0.1.1",
        "fastapi[standard]",
        "safetensors",
    )
    # Install mediapipe separately
    .pip_install("mediapipe==0.10.9")
    # Ensure numpy stays at 1.x after all installs
    .run_commands("pip install 'numpy<2.0.0' --force-reinstall")
    # Copy the entire project
    .add_local_dir(".", "/app", ignore=[".git", "__pycache__", "*.pyc", "temp/", "checkpoints/", ".venv/", "venv/", "*.egg-info"])
)


@app.function(
    image=image,
    gpu="A10G",
    timeout=600,
    volumes={CHECKPOINT_DIR: volume},
)
def download_models():
    """Download model checkpoints to the persistent volume."""
    import subprocess
    import os

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(f"{CHECKPOINT_DIR}/whisper", exist_ok=True)

    print("Downloading LatentSync UNet checkpoint...")
    subprocess.run(
        [
            "huggingface-cli", "download",
            "ByteDance/LatentSync-1.6",
            "latentsync_unet.pt",
            "--local-dir", CHECKPOINT_DIR,
        ],
        check=True,
    )

    print("Downloading Whisper tiny checkpoint...")
    subprocess.run(
        [
            "huggingface-cli", "download",
            "ByteDance/LatentSync-1.6",
            "whisper/tiny.pt",
            "--local-dir", CHECKPOINT_DIR,
        ],
        check=True,
    )

    volume.commit()
    print("✅ Models downloaded successfully!")
    return "Models downloaded successfully!"


@app.cls(
    image=image,
    gpu="A10G",  # 24GB VRAM - sufficient for LatentSync 1.6 (needs 18GB)
    timeout=1200,
    volumes={CHECKPOINT_DIR: volume},
    scaledown_window=300,
)
class LatentSyncInference:
    """LatentSync inference class for lip-sync generation."""

    @modal.enter()
    def setup(self):
        """Initialize the model on container start."""
        import sys
        import os

        # Add project to path
        sys.path.insert(0, "/app")
        os.chdir("/app")

        # Create symlink for checkpoints
        if not os.path.exists("/app/checkpoints"):
            os.symlink(CHECKPOINT_DIR, "/app/checkpoints")

        # Pre-import modules to warm up
        from omegaconf import OmegaConf
        import torch
        from diffusers import AutoencoderKL, DDIMScheduler
        from latentsync.models.unet import UNet3DConditionModel
        from latentsync.pipelines.lipsync_pipeline import LipsyncPipeline
        from latentsync.whisper.audio2feature import Audio2Feature
        from DeepCache import DeepCacheSDHelper

        # Load config
        config_path = "/app/configs/unet/stage2_512.yaml"
        self.config = OmegaConf.load(config_path)

        # Check GPU capabilities
        is_fp16_supported = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] > 7
        self.dtype = torch.float16 if is_fp16_supported else torch.float32

        print(f"Using dtype: {self.dtype}")
        print(f"CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")

        # Load scheduler
        self.scheduler = DDIMScheduler.from_pretrained("/app/configs")

        # Load audio encoder (Whisper)
        whisper_model_path = f"{CHECKPOINT_DIR}/whisper/tiny.pt"
        self.audio_encoder = Audio2Feature(
            model_path=whisper_model_path,
            device="cuda",
            num_frames=self.config.data.num_frames,
            audio_feat_length=self.config.data.audio_feat_length,
        )

        # Load VAE
        self.vae = AutoencoderKL.from_pretrained(
            "stabilityai/sd-vae-ft-mse",
            torch_dtype=self.dtype,
        )
        self.vae.config.scaling_factor = 0.18215
        self.vae.config.shift_factor = 0

        # Load UNet
        ckpt_path = f"{CHECKPOINT_DIR}/latentsync_unet.pt"
        unet, _ = UNet3DConditionModel.from_pretrained(
            OmegaConf.to_container(self.config.model),
            ckpt_path,
            device="cpu",
        )
        self.unet = unet.to(dtype=self.dtype)

        # Create pipeline
        self.pipeline = LipsyncPipeline(
            vae=self.vae,
            audio_encoder=self.audio_encoder,
            unet=self.unet,
            scheduler=self.scheduler,
        ).to("cuda")

        # Enable DeepCache for faster inference
        self.helper = DeepCacheSDHelper(pipe=self.pipeline)
        self.helper.set_params(cache_interval=3, cache_branch_id=0)
        self.helper.enable()

        print("✅ Model loaded successfully!")

    @modal.method()
    def generate(
        self,
        video_bytes: bytes,
        audio_bytes: bytes,
        inference_steps: int = 20,
        guidance_scale: float = 1.5,
        seed: int = 1247,
    ) -> bytes:
        """
        Run lip-sync inference.

        Args:
            video_bytes: Input video as bytes
            audio_bytes: Input audio as bytes
            inference_steps: Number of diffusion steps (20-50)
            guidance_scale: Guidance scale (1.0-3.0)
            seed: Random seed for reproducibility

        Returns:
            Generated video as bytes
        """
        import tempfile
        import os
        import torch
        from accelerate.utils import set_seed

        with tempfile.TemporaryDirectory() as tmpdir:
            # Save input files
            video_path = os.path.join(tmpdir, "input.mp4")
            audio_path = os.path.join(tmpdir, "input.wav")
            output_path = os.path.join(tmpdir, "output.mp4")

            with open(video_path, "wb") as f:
                f.write(video_bytes)
            with open(audio_path, "wb") as f:
                f.write(audio_bytes)

            # Set seed
            if seed != -1:
                set_seed(seed)
            else:
                torch.seed()

            print(f"Running inference with {inference_steps} steps, guidance_scale={guidance_scale}")

            # Run pipeline
            self.pipeline(
                video_path=video_path,
                audio_path=audio_path,
                video_out_path=output_path,
                num_frames=self.config.data.num_frames,
                num_inference_steps=inference_steps,
                guidance_scale=guidance_scale,
                weight_dtype=self.dtype,
                width=self.config.data.resolution,
                height=self.config.data.resolution,
                mask_image_path=self.config.data.mask_image_path,
                temp_dir=tmpdir,
            )

            # Read and return output
            with open(output_path, "rb") as f:
                return f.read()


@app.function(
    image=image,
    gpu="A10G",
    timeout=1200,
    volumes={CHECKPOINT_DIR: volume},
)
@modal.fastapi_endpoint(method="POST", docs=True)
def inference_endpoint(item: dict) -> dict:
    """
    Web endpoint for lip-sync inference.

    Request body (JSON):
        - video: Base64-encoded video file
        - audio: Base64-encoded audio file
        - inference_steps: Number of steps (default: 20)
        - guidance_scale: Guidance scale (default: 1.5)
        - seed: Random seed (default: 1247)

    Returns:
        - video: Base64-encoded output video
    """
    import base64

    video_b64 = item.get("video")
    audio_b64 = item.get("audio")
    inference_steps = item.get("inference_steps", 20)
    guidance_scale = item.get("guidance_scale", 1.5)
    seed = item.get("seed", 1247)

    if not video_b64 or not audio_b64:
        return {"error": "Both 'video' and 'audio' fields are required"}

    # Decode inputs
    video_bytes = base64.b64decode(video_b64)
    audio_bytes = base64.b64decode(audio_b64)

    # Run inference
    model = LatentSyncInference()
    result = model.generate.remote(
        video_bytes=video_bytes,
        audio_bytes=audio_bytes,
        inference_steps=inference_steps,
        guidance_scale=guidance_scale,
        seed=seed,
    )

    return {"video": base64.b64encode(result).decode()}


@app.local_entrypoint()
def main(
    video_path: str = "assets/demo1_video.mp4",
    audio_path: str = "assets/demo1_audio.wav",
    output_path: str = "output.mp4",
    inference_steps: int = 20,
    guidance_scale: float = 1.5,
    seed: int = 1247,
    download_only: bool = False,
):
    """
    CLI entrypoint for LatentSync inference.

    Args:
        video_path: Path to input video
        audio_path: Path to input audio
        output_path: Path for output video
        inference_steps: Number of diffusion steps
        guidance_scale: Guidance scale
        seed: Random seed
        download_only: Only download models, don't run inference
    """
    if download_only:
        print("Downloading models...")
        result = download_models.remote()
        print(result)
        return

    print(f"Processing video: {video_path}")
    print(f"Audio: {audio_path}")
    print(f"Output: {output_path}")

    # Read input files
    with open(video_path, "rb") as f:
        video_bytes = f.read()
    with open(audio_path, "rb") as f:
        audio_bytes = f.read()

    # Run inference
    model = LatentSyncInference()
    result = model.generate.remote(
        video_bytes=video_bytes,
        audio_bytes=audio_bytes,
        inference_steps=inference_steps,
        guidance_scale=guidance_scale,
        seed=seed,
    )

    # Save output
    with open(output_path, "wb") as f:
        f.write(result)

    print(f"✅ Video saved to: {output_path}")
