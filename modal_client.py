"""
LatentSync Modal Client

Python client for calling the deployed LatentSync Modal app.

Usage:
    from modal_client import LatentSyncClient

    client = LatentSyncClient()
    client.generate("video.mp4", "audio.wav", "output.mp4")
"""

import base64
from pathlib import Path
from typing import Optional


class LatentSyncClient:
    """Client for interacting with LatentSync deployed on Modal."""

    def __init__(self):
        """Initialize the client."""
        try:
            import modal
            self.modal = modal
        except ImportError:
            raise ImportError("Modal is not installed. Run: pip install modal")

    def generate(
        self,
        video_path: str,
        audio_path: str,
        output_path: str,
        inference_steps: int = 20,
        guidance_scale: float = 1.5,
        seed: int = 1247,
    ) -> str:
        """
        Generate a lip-synced video.

        Args:
            video_path: Path to input video file
            audio_path: Path to input audio file
            output_path: Path for output video file
            inference_steps: Number of diffusion steps (20-50)
            guidance_scale: Guidance scale (1.0-3.0)
            seed: Random seed for reproducibility

        Returns:
            Path to the generated video file
        """
        # Read input files
        video_path = Path(video_path)
        audio_path = Path(audio_path)
        output_path = Path(output_path)

        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        with open(video_path, "rb") as f:
            video_bytes = f.read()
        with open(audio_path, "rb") as f:
            audio_bytes = f.read()

        # Get the deployed class
        LatentSyncInference = self.modal.Cls.lookup("latentsync", "LatentSyncInference")
        model = LatentSyncInference()

        # Run inference
        print(f"Processing video: {video_path}")
        print(f"Audio: {audio_path}")
        print(f"Inference steps: {inference_steps}, Guidance scale: {guidance_scale}")

        result = model.generate.remote(
            video_bytes=video_bytes,
            audio_bytes=audio_bytes,
            inference_steps=inference_steps,
            guidance_scale=guidance_scale,
            seed=seed,
        )

        # Save output
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "wb") as f:
            f.write(result)

        print(f"✅ Video saved to: {output_path}")
        return str(output_path)

    def generate_via_api(
        self,
        video_path: str,
        audio_path: str,
        output_path: str,
        endpoint_url: str,
        inference_steps: int = 20,
        guidance_scale: float = 1.5,
        seed: int = 1247,
    ) -> str:
        """
        Generate a lip-synced video via the web endpoint.

        Args:
            video_path: Path to input video file
            audio_path: Path to input audio file
            output_path: Path for output video file
            endpoint_url: The Modal web endpoint URL
            inference_steps: Number of diffusion steps
            guidance_scale: Guidance scale
            seed: Random seed

        Returns:
            Path to the generated video file
        """
        import requests

        video_path = Path(video_path)
        audio_path = Path(audio_path)
        output_path = Path(output_path)

        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        # Read and encode files
        with open(video_path, "rb") as f:
            video_b64 = base64.b64encode(f.read()).decode()
        with open(audio_path, "rb") as f:
            audio_b64 = base64.b64encode(f.read()).decode()

        # Make request
        payload = {
            "video": video_b64,
            "audio": audio_b64,
            "inference_steps": inference_steps,
            "guidance_scale": guidance_scale,
            "seed": seed,
        }

        print(f"Sending request to: {endpoint_url}")
        response = requests.post(endpoint_url, json=payload, timeout=1200)
        response.raise_for_status()

        result = response.json()
        if "error" in result:
            raise RuntimeError(result["error"])

        # Decode and save output
        output_bytes = base64.b64decode(result["video"])
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "wb") as f:
            f.write(output_bytes)

        print(f"✅ Video saved to: {output_path}")
        return str(output_path)


def main():
    """CLI for the Modal client."""
    import argparse

    parser = argparse.ArgumentParser(description="LatentSync Modal Client")
    parser.add_argument("--video", "-v", required=True, help="Input video path")
    parser.add_argument("--audio", "-a", required=True, help="Input audio path")
    parser.add_argument("--output", "-o", default="output.mp4", help="Output video path")
    parser.add_argument("--steps", type=int, default=20, help="Inference steps (20-50)")
    parser.add_argument("--guidance", type=float, default=1.5, help="Guidance scale (1.0-3.0)")
    parser.add_argument("--seed", type=int, default=1247, help="Random seed")
    parser.add_argument("--endpoint", help="Use web endpoint URL instead of Modal SDK")

    args = parser.parse_args()

    client = LatentSyncClient()

    if args.endpoint:
        client.generate_via_api(
            video_path=args.video,
            audio_path=args.audio,
            output_path=args.output,
            endpoint_url=args.endpoint,
            inference_steps=args.steps,
            guidance_scale=args.guidance,
            seed=args.seed,
        )
    else:
        client.generate(
            video_path=args.video,
            audio_path=args.audio,
            output_path=args.output,
            inference_steps=args.steps,
            guidance_scale=args.guidance,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
