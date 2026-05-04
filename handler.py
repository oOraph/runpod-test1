import base64
import io
import os

import runpod
import torch
from diffusers import DiffusionPipeline

MODEL_PATH = os.environ.get("MODEL_PATH", "/runpod-volume/sdxl-base")

# Loaded once at worker startup, reused across jobs
pipe = DiffusionPipeline.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.float16,
    variant="fp16",
    use_safetensors=True,
    local_files_only=True,
)
pipe.to("cuda")


def handler(job):
    params = job["input"]

    prompt = params["prompt"]
    negative_prompt = params.get("negative_prompt", "")
    steps = params.get("num_inference_steps", 30)
    guidance_scale = params.get("guidance_scale", 7.5)
    width = params.get("width", 1024)
    height = params.get("height", 1024)
    seed = params.get("seed")

    generator = torch.Generator("cuda").manual_seed(seed) if seed is not None else None

    image = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        num_inference_steps=steps,
        guidance_scale=guidance_scale,
        width=width,
        height=height,
        generator=generator,
    ).images[0]

    buf = io.BytesIO()
    image.save(buf, format="PNG")
    image_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    return {
        "image_b64": image_b64,
        "prompt": prompt,
        "seed": seed,
    }


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
