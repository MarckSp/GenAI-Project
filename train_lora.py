"""
LoRA fine-tuning for interior-design style transfer on Stable Diffusion v1.5.

Dataset : hammer888/interior_style_dataset (Parquet, columns: image, text)
Target HW: single NVIDIA T4 (16 GB), Google Colab
Recipe  : fp16 mixed precision, batch size 1, gradient accumulation,
          LoRA on UNet attention projections only (q/k/v/out).

Run on Colab (after !pip install diffusers transformers accelerate peft datasets wandb):

    accelerate launch --mixed_precision="fp16" train_lora.py \
        --pretrained_model_name_or_path="runwayml/stable-diffusion-v1-5" \
        --dataset_name="hammer888/interior_style_dataset" \
        --output_dir="./lora-interior" \
        --resolution=512 \
        --train_batch_size=1 \
        --gradient_accumulation_steps=4 \
        --max_train_steps=1500 \
        --learning_rate=1e-4 \
        --lr_scheduler="cosine" \
        --lr_warmup_steps=100 \
        --rank=8 \
        --report_to="wandb" \
        --seed=42
"""

import argparse
import math
import os
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import set_seed
from datasets import load_dataset
from diffusers import (
    AutoencoderKL,
    DDPMScheduler,
    StableDiffusionPipeline,
    UNet2DConditionModel,
)
from diffusers.optimization import get_scheduler
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict
from diffusers.utils import convert_state_dict_to_diffusers
from torchvision import transforms
from transformers import CLIPTextModel, CLIPTokenizer


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pretrained_model_name_or_path", type=str, default="runwayml/stable-diffusion-v1-5")
    p.add_argument("--dataset_name", type=str, default="hammer888/interior_style_dataset")
    p.add_argument("--image_column", type=str, default="image")
    p.add_argument("--caption_column", type=str, default="text")
    p.add_argument("--output_dir", type=str, default="./lora-interior")
    p.add_argument("--resolution", type=int, default=512)
    p.add_argument("--center_crop", action="store_true", default=True)
    p.add_argument("--random_flip", action="store_true", default=True)
    p.add_argument("--train_batch_size", type=int, default=1)
    p.add_argument("--gradient_accumulation_steps", type=int, default=4)
    p.add_argument("--max_train_steps", type=int, default=1500)
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--lr_scheduler", type=str, default="cosine")
    p.add_argument("--lr_warmup_steps", type=int, default=100)
    p.add_argument("--rank", type=int, default=8, help="LoRA rank r. 4-16 is a good range for SD1.5.")
    p.add_argument("--mixed_precision", type=str, default="fp16", choices=["no", "fp16", "bf16"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--checkpointing_steps", type=int, default=500)
    p.add_argument("--report_to", type=str, default="wandb")
    p.add_argument("--wandb_project", type=str, default="interior-style-lora")
    return p.parse_args()


def main():
    args = parse_args()

    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=args.report_to,
    )
    if args.seed is not None:
        set_seed(args.seed)
    if accelerator.is_main_process:
        os.makedirs(args.output_dir, exist_ok=True)

    # --- Load tokenizer / frozen models ---
    tokenizer = CLIPTokenizer.from_pretrained(args.pretrained_model_name_or_path, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(args.pretrained_model_name_or_path, subfolder="text_encoder")
    vae = AutoencoderKL.from_pretrained(args.pretrained_model_name_or_path, subfolder="vae")
    unet = UNet2DConditionModel.from_pretrained(args.pretrained_model_name_or_path, subfolder="unet")
    noise_scheduler = DDPMScheduler.from_pretrained(args.pretrained_model_name_or_path, subfolder="scheduler")

    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    unet.requires_grad_(False)

    weight_dtype = torch.float16 if args.mixed_precision == "fp16" else torch.float32
    vae.to(accelerator.device, dtype=weight_dtype)
    text_encoder.to(accelerator.device, dtype=weight_dtype)
    # UNet stays fp32 on its trainable LoRA params; PEFT wraps it.

    # --- LoRA config: target the SD1.5 attention projections ---
    # These are the same modules the diffusers train_text_to_image_lora.py example uses.
    unet_lora_config = LoraConfig(
        r=args.rank,
        lora_alpha=args.rank,
        init_lora_weights="gaussian",
        target_modules=["to_q", "to_k", "to_v", "to_out.0"],
    )
    unet.add_adapter(unet_lora_config)

    # Enable memory-efficient attention if available (xformers); harmless on T4.
    try:
        unet.enable_xformers_memory_efficient_attention()
    except Exception:
        pass
    unet.enable_gradient_checkpointing()

    lora_params = [p for p in unet.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(lora_params, lr=args.learning_rate, weight_decay=1e-2)

    # --- Dataset ---
    dataset = load_dataset(args.dataset_name, split="train")

    train_tfm = transforms.Compose([
        transforms.Resize(args.resolution, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.CenterCrop(args.resolution) if args.center_crop else transforms.RandomCrop(args.resolution),
        transforms.RandomHorizontalFlip() if args.random_flip else transforms.Lambda(lambda x: x),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),  # diffusers VAE expects [-1, 1]
    ])

    def tokenize(captions):
        return tokenizer(
            captions,
            max_length=tokenizer.model_max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).input_ids

    def preprocess(examples):
        images = [img.convert("RGB") for img in examples[args.image_column]]
        examples["pixel_values"] = [train_tfm(img) for img in images]
        captions = [str(c) if c is not None else "" for c in examples[args.caption_column]]
        examples["input_ids"] = tokenize(captions)
        return examples

    dataset = dataset.with_transform(preprocess)

    def collate(batch):
        pixel_values = torch.stack([b["pixel_values"] for b in batch]).to(memory_format=torch.contiguous_format).float()
        input_ids = torch.stack([b["input_ids"] for b in batch])
        return {"pixel_values": pixel_values, "input_ids": input_ids}

    train_dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.train_batch_size,
        shuffle=True,
        collate_fn=collate,
        num_workers=2,
    )

    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    num_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
        num_training_steps=args.max_train_steps * accelerator.num_processes,
    )

    unet, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        unet, optimizer, train_dataloader, lr_scheduler
    )

    if accelerator.is_main_process:
        accelerator.init_trackers(args.wandb_project, config=vars(args))

    global_step = 0
    for epoch in range(num_epochs):
        unet.train()
        for batch in train_dataloader:
            with accelerator.accumulate(unet):
                # Encode image -> latent
                with torch.no_grad():
                    latents = vae.encode(batch["pixel_values"].to(dtype=weight_dtype)).latent_dist.sample()
                    latents = latents * vae.config.scaling_factor
                    encoder_hidden_states = text_encoder(batch["input_ids"])[0]

                noise = torch.randn_like(latents)
                bsz = latents.shape[0]
                timesteps = torch.randint(
                    0, noise_scheduler.config.num_train_timesteps, (bsz,), device=latents.device
                ).long()
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

                model_pred = unet(noisy_latents, timesteps, encoder_hidden_states).sample
                target = noise  # epsilon-prediction
                loss = F.mse_loss(model_pred.float(), target.float(), reduction="mean")

                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(lora_params, 1.0)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if accelerator.sync_gradients:
                global_step += 1
                if accelerator.is_main_process:
                    accelerator.log({"loss": loss.detach().item(), "lr": lr_scheduler.get_last_lr()[0]}, step=global_step)
                if global_step % args.checkpointing_steps == 0 and accelerator.is_main_process:
                    ckpt_dir = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                    os.makedirs(ckpt_dir, exist_ok=True)
                    unwrapped = accelerator.unwrap_model(unet)
                    lora_sd = convert_state_dict_to_diffusers(get_peft_model_state_dict(unwrapped))
                    StableDiffusionPipeline.save_lora_weights(save_directory=ckpt_dir, unet_lora_layers=lora_sd)

                if global_step >= args.max_train_steps:
                    break
        if global_step >= args.max_train_steps:
            break

    # --- Final save ---
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        unwrapped = accelerator.unwrap_model(unet)
        lora_sd = convert_state_dict_to_diffusers(get_peft_model_state_dict(unwrapped))
        StableDiffusionPipeline.save_lora_weights(save_directory=args.output_dir, unet_lora_layers=lora_sd)
        print(f"Saved LoRA weights to {args.output_dir}")
    accelerator.end_training()


if __name__ == "__main__":
    main()
