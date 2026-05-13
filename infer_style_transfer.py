"""
Inference: interior-room style transfer with SD1.5 + LoRA + ControlNet (MLSD).

Why MLSD (Mobile Line Segment Detector) and NOT Canny:
    MLSD detects long, *straight* line segments — exactly the architectural
    cues we want to preserve (walls, ceiling lines, window frames, door
    edges, floor boundaries). Canny preserves every edge including the
    soft contours of the existing furniture/textiles, which prevents the
    LoRA from re-imagining those objects in the target style. With MLSD,
    geometry is locked while sofas, rugs, lighting, color palette and
    materials are free to change.

Run on Colab (after !pip install diffusers transformers accelerate peft controlnet_aux xformers):

    python infer_style_transfer.py \
        --base_model="runwayml/stable-diffusion-v1-5" \
        --lora_dir="./lora-interior" \
        --input_image="./my_room.jpg" \
        --prompt="a Scandinavian style living room, light wood, white walls, soft daylight" \
        --negative_prompt="lowres, blurry, distorted geometry, deformed walls" \
        --output="./out.png" \
        --guidance_scale=7.5 \
        --strength=0.75 \
        --controlnet_scale=0.9 \
        --steps=30 \
        --seed=42
"""

import argparse

import torch
from PIL import Image

from diffusers import (
    ControlNetModel,
    StableDiffusionControlNetImg2ImgPipeline,
    UniPCMultistepScheduler,
)
from controlnet_aux import MLSDdetector


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base_model", type=str, default="runwayml/stable-diffusion-v1-5")
    p.add_argument("--controlnet_model", type=str, default="lllyasviel/sd-controlnet-mlsd")
    p.add_argument("--mlsd_detector", type=str, default="lllyasviel/Annotators")
    p.add_argument("--lora_dir", type=str, required=True,
                   help="Directory containing pytorch_lora_weights.safetensors from train_lora.py")
    p.add_argument("--lora_scale", type=float, default=0.8,
                   help="0.0 = no style; 1.0 = full LoRA strength. Start at 0.7-0.9.")
    p.add_argument("--input_image", type=str, required=True)
    p.add_argument("--prompt", type=str, required=True)
    p.add_argument("--negative_prompt", type=str,
                   default="lowres, blurry, distorted geometry, deformed walls, warped windows, "
                           "extra furniture, text, watermark")
    p.add_argument("--output", type=str, default="./out.png")
    p.add_argument("--resolution", type=int, default=512)

    # ----- The three knobs that matter most for style transfer -----
    # guidance_scale (CFG): how strictly the sample obeys the prompt.
    #   * 5-7   : looser, more natural; the room reads as the source with
    #             stylistic flavour mixed in. Good when LoRA is well-trained.
    #   * 7-9   : balanced, the default sweet spot for SD1.5.
    #   * >12   : prompt-faithful but over-saturated / "burnt" textures.
    p.add_argument("--guidance_scale", type=float, default=7.5)

    # strength (img2img denoising strength): how much of the source image
    # we throw away before re-denoising.
    #   * 0.2-0.4 : keeps source furniture mostly intact, only recolours.
    #   * 0.5-0.7 : re-textures surfaces, swaps fabrics, keeps layout.
    #   * 0.75-0.9: aggressive restyle — new furniture silhouettes possible.
    # MLSD ControlNet still anchors walls/windows/doors at any strength,
    # so we can push higher than a plain img2img pipeline would tolerate.
    p.add_argument("--strength", type=float, default=0.75)

    # controlnet_conditioning_scale: how strongly MLSD lines constrain the
    # output. 1.0 = rigid architecture; 0.6-0.8 lets the model deviate
    # slightly for more natural perspective.
    p.add_argument("--controlnet_scale", type=float, default=0.9)

    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def load_and_resize(path, resolution):
    img = Image.open(path).convert("RGB")
    # Resize so the shorter side == resolution, then centre-crop to square.
    w, h = img.size
    scale = resolution / min(w, h)
    img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    left = (img.width - resolution) // 2
    top = (img.height - resolution) // 2
    return img.crop((left, top, left + resolution, top + resolution))


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    # --- 1. Load the room image and extract MLSD straight-line map ---
    room = load_and_resize(args.input_image, args.resolution)
    mlsd = MLSDdetector.from_pretrained(args.mlsd_detector)
    # value_threshold / distance_threshold control sensitivity; defaults
    # are tuned for indoor scenes. Lower value_threshold to catch fainter
    # lines (e.g. trim moulding) at the cost of more clutter.
    control_image = mlsd(room, thr_v=0.1, thr_d=0.1)

    # --- 2. Build pipeline: ControlNet + SD1.5 img2img ---
    controlnet = ControlNetModel.from_pretrained(args.controlnet_model, torch_dtype=dtype)
    pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
        args.base_model,
        controlnet=controlnet,
        torch_dtype=dtype,
        safety_checker=None,
        requires_safety_checker=False,
    )

    # UniPC: high quality in ~20-30 steps; cheaper than DPM++ on T4.
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)

    # --- 3. Attach the trained LoRA adapter ---
    # The directory written by train_lora.py contains pytorch_lora_weights.safetensors.
    pipe.load_lora_weights(args.lora_dir)
    # cross_attention_kwargs={"scale": ...} is the per-call override.

    # --- 4. Memory optimisations for 16 GB T4 ---
    # Order matters: enable xformers BEFORE cpu_offload installs hooks.
    try:
        pipe.enable_xformers_memory_efficient_attention()
    except Exception as e:
        print(f"[warn] xformers not available, falling back to PyTorch SDPA: {e}")
    pipe.enable_vae_slicing()
    pipe.enable_vae_tiling()
    # cpu_offload moves each submodule (text encoder, UNet, VAE, ControlNet)
    # to GPU only when its forward pass runs. Slower than .to('cuda') but
    # peak VRAM drops well below 8 GB, leaving headroom for batching.
    pipe.enable_model_cpu_offload()

    generator = torch.Generator(device=device).manual_seed(args.seed)

    # --- 5. Generate ---
    result = pipe(
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        image=room,                       # init image for img2img
        control_image=control_image,      # MLSD line map for ControlNet
        num_inference_steps=args.steps,
        guidance_scale=args.guidance_scale,
        strength=args.strength,
        controlnet_conditioning_scale=args.controlnet_scale,
        generator=generator,
        cross_attention_kwargs={"scale": args.lora_scale},
    ).images[0]

    result.save(args.output)
    # Also save the MLSD map next to the output — useful for the report
    # to visualise what geometry the model was constrained to.
    control_image.save(args.output.replace(".png", "_mlsd.png").replace(".jpg", "_mlsd.png"))
    print(f"Saved -> {args.output}")


if __name__ == "__main__":
    main()
