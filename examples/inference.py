import torch
import argparse
from openmind import is_torch_npu_available
from openmind_hub import snapshot_download
from diffusers import DiffusionPipeline

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        help="Path to model",
        default=None,
    )

    args = parser.parse_args()

    return args

def main():
    args = parse_args()
    if args.model_name_or_path:
        model_path = args.model_name_or_path
    else:
        model_path = snapshot_download("PyTorch-NPU/stable-diffusion-xl-base-1.0", revision="main", resume_download=True,
                                    ignore_patterns=["*.h5", "*.ot", "*.mspack"])
    if is_torch_npu_available():
        device = "npu:0"
    else:
        device = "cpu"
    pipe = DiffusionPipeline.from_pretrained(model_path, torch_dtype=torch.float16, use_safetensors=True, variant="fp16")
    pipe = pipe.to(device)
    prompt = "An astronaut riding a green horse"
    images = pipe(prompt=prompt).images[0]
    images.save("astronaut_riding_horse.jpg")


if __name__ == "__main__":
    main()
