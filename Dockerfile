FROM nvidia/cuda:12.1.0-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 python3-pip \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download the model into the image so cold starts don't hit the network
RUN python3 -c "\
from diffusers import DiffusionPipeline; \
import torch; \
DiffusionPipeline.from_pretrained( \
    'stabilityai/stable-diffusion-xl-base-1.0', \
    torch_dtype=torch.float16, \
    variant='fp16', \
    use_safetensors=True, \
)"

COPY handler.py .

CMD ["python3", "-u", "handler.py"]
