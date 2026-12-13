import argparse
from datetime import datetime
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image
import torch
from torchvision.transforms import Compose, Lambda, ToPILImage
from torchvision.utils import save_image

from ex02_diffusion import (
    Diffusion,
    cosine_beta_schedule,
    linear_beta_schedule,
    sigmoid_beta_schedule,
)
from ex02_model import Unet


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run inference and save timestamped, model-tagged snapshots from a diffusion checkpoint"
    )
    parser.add_argument(
        "--ckpt_path",
        type=str,
        required=True,
        help="Path to the saved model checkpoint (.pt)",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default=None,
        help="Optional custom label for the model/run (defaults to checkpoint parent dir + filename)",
    )
    parser.add_argument(
        "--config_path",
        type=str,
        default=None,
        help="Optional path to config.json from training to auto-fill matching hyperparameters",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="outputs/inference",
        help="Base directory where timestamped run folders and files are saved",
    )
    parser.add_argument(
        "--num_images",
        type=int,
        default=8,
        help="Number of images to generate in the batch",
    )
    parser.add_argument(
        "--image_size",
        type=int,
        default=32,
        help="Spatial height/width of generated images",
    )
    parser.add_argument(
        "--channels",
        type=int,
        default=3,
        help="Number of image channels",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=100,
        help="Number of diffusion timesteps",
    )
    parser.add_argument(
        "--schedule",
        type=str,
        default="linear",
        choices=["linear", "cosine", "sigmoid"],
        help="Beta noise schedule used during training",
    )
    parser.add_argument(
        "--guided_diff",
        action="store_true",
        help="Enable classifier-free guidance during sampling",
    )
    parser.add_argument(
        "--class_label",
        type=int,
        default=1,
        help="Target class label when --guided_diff is enabled",
    )
    parser.add_argument(
        "--guidance_factor",
        type=float,
        default=5.0,
        help="Classifier-free guidance scale when --guided_diff is enabled",
    )
    parser.add_argument(
        "--null_class",
        type=int,
        default=10,
        help="Null class token ID used for unconditional guidance",
    )
    parser.add_argument(
        "--step_stride",
        type=int,
        default=None,
        help="Save a snapshot every N reverse steps (default: max(1, timesteps // 15))",
    )
    parser.add_argument(
        "--sample_idx",
        type=int,
        default=0,
        help="Batch index (0 <= sample_idx < num_images) used for strip and GIF snapshots",
    )
    parser.add_argument(
        "--duration_ms",
        type=int,
        default=120,
        help="Frame duration in milliseconds for reverse_process.gif",
    )
    parser.add_argument(
        "--upscale",
        type=int,
        default=4,
        help="Nearest-neighbor upscale factor for reverse_process.gif",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1234,
        help="Random seed for reproducible initial noise",
    )
    parser.add_argument(
        "--no_cuda",
        action="store_true",
        help="Force CPU execution even if CUDA is available",
    )
    return parser.parse_args()


def sanitize_token(value: str) -> str:
    """Keep only filesystem-safe characters for filenames."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", value.strip())
    return cleaned.strip("-_") or "model"


def build_run_tag(args) -> tuple[str, str]:
    """Create a descriptive tag containing model/checkpoint name, key settings, and datetime."""
    ckpt_path = Path(args.ckpt_path)
    if args.model_name:
        raw_model_name = args.model_name
    else:
        parent_name = ckpt_path.parent.name
        raw_model_name = f"{parent_name}_{ckpt_path.stem}" if parent_name else ckpt_path.stem

    model_tag = sanitize_token(raw_model_name)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    parts = [
        model_tag,
        args.schedule,
        f"T{args.timesteps}",
    ]
    if args.guided_diff:
        parts.append(f"cfg-c{args.class_label}-g{args.guidance_factor:g}")
    parts.append(f"seed{args.seed}")
    parts.append(timestamp)

    return "_".join(parts), timestamp


def apply_config_defaults(args):
    """Populate architecture/diffusion settings from config.json if not explicitly overridden."""
    if args.config_path is None:
        return args

    cfg_path = Path(args.config_path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    with open(cfg_path, "r") as f:
        cfg = json.load(f)

    for key in ("timesteps", "schedule", "guided_diff", "class_label", "guidance_factor"):
        if key in cfg and getattr(args, key) is None:
            setattr(args, key, cfg[key])

    return args


def build_reverse_transform():
    """Convert a CHW tensor in [-1, 1] to a PIL RGB Image."""
    return Compose([
        Lambda(lambda t: (t.clamp(-1.0, 1.0) + 1.0) / 2.0),
        Lambda(lambda t: t.permute(1, 2, 0)),
        Lambda(lambda t: (t * 255.0).round()),
        Lambda(lambda t: t.numpy().astype(np.uint8)),
        ToPILImage(),
    ])


def tensor_to_pil(img_tensor: torch.Tensor, reverse_transform) -> Image.Image:
    return reverse_transform(img_tensor.detach().cpu())


def save_gif(frames, out_path: Path, duration_ms=120, upscale=4):
    if not frames:
        return

    out_path.parent.mkdir(parents=True, exist_ok=True)
    resized = [
        f.resize((f.width * upscale, f.height * upscale), resample=Image.NEAREST)
        if upscale > 1
        else f
        for f in frames
    ]
    resized[0].save(
        out_path,
        save_all=True,
        append_images=resized[1:],
        duration=duration_ms,
        loop=0,
    )


def build_diffusor(timesteps: int, schedule: str, image_size: int, device: str) -> Diffusion:
    scale = 1000.0 / timesteps
    if schedule == "linear":
        scheduler = lambda x: linear_beta_schedule(scale * 0.0001, scale * 0.02, x)
    elif schedule == "sigmoid":
        scheduler = lambda x: sigmoid_beta_schedule(scale * 0.0001, scale * 0.02, x)
    elif schedule == "cosine":
        scheduler = lambda x: cosine_beta_schedule(x)
    else:
        raise ValueError(f"Unsupported schedule: {schedule}")

    return Diffusion(timesteps, scheduler, image_size, device)


def load_model_checkpoint(model: torch.nn.Module, ckpt_path: Path, device: str) -> torch.nn.Module:
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    checkpoint = torch.load(ckpt_path, map_location=device)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    elif isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)
    model.eval()
    return model


@torch.no_grad()
def run_inference(args):
    if args.num_images < 1:
        raise ValueError("--num_images must be at least 1")
    if not (0 <= args.sample_idx < args.num_images):
        raise ValueError(f"--sample_idx ({args.sample_idx}) must be in [0, {args.num_images - 1}]")

    torch.manual_seed(args.seed)
    if torch.cuda.is_available() and not args.no_cuda:
        torch.cuda.manual_seed_all(args.seed)
        device = "cuda"
    else:
        device = "cpu"

    ckpt_path = Path(args.ckpt_path)
    run_tag, timestamp = build_run_tag(args)

    # Create a dedicated subfolder per run and prefix every output file with run_tag
    run_dir = Path(args.out_dir) / run_tag
    run_dir.mkdir(parents=True, exist_ok=True)

    model = Unet(
        dim=args.image_size,
        channels=args.channels,
        dim_mults=(1, 2, 4),
        class_free_guidance=args.guided_diff,
    ).to(device)
    load_model_checkpoint(model, ckpt_path, device)

    diffusor = build_diffusor(
        timesteps=args.timesteps,
        schedule=args.schedule,
        image_size=args.image_size,
        device=device,
    )

    step_stride = (
        args.step_stride
        if args.step_stride is not None
        else max(1, diffusor.timesteps // 15)
    )
    if step_stride < 1:
        raise ValueError("--step_stride must be at least 1")

    reverse_transform = build_reverse_transform()

    img = torch.randn(
        (args.num_images, args.channels, args.image_size, args.image_size),
        device=device,
    )
    snapshots = [(diffusor.timesteps, img.detach().cpu())]

    y_arg = (
        torch.full((args.num_images,), args.class_label, device=device, dtype=torch.long)
        if args.guided_diff and args.class_label is not None
        else None
    )
    guidance_arg = args.guidance_factor if args.guided_diff else 0.0

    for t_index in reversed(range(diffusor.timesteps)):
        t = torch.full((args.num_images,), t_index, device=device, dtype=torch.long)
        img = diffusor.p_sample(
            model,
            img,
            t,
            t_index,
            y=y_arg,
            guidance_factor=guidance_arg,
            null_class=args.null_class,
        )
        if t_index % step_stride == 0 or t_index == 0:
            snapshots.append((t_index, img.detach().cpu()))

    samples_path = run_dir / f"{run_tag}_samples.png"
    strip_path = run_dir / f"{run_tag}_timestep_strip.png"
    gif_path = run_dir / f"{run_tag}_reverse_process.gif"
    meta_path = run_dir / f"{run_tag}_metadata.json"

    # Save final grid (x_0)
    samples_01 = (img.clamp(-1.0, 1.0) + 1.0) / 2.0
    save_image(samples_01, samples_path, nrow=min(args.num_images, 4))

    # Save snapshot strip and animated GIF for one chosen sample
    frames = [tensor_to_pil(batch[args.sample_idx], reverse_transform) for _, batch in snapshots]
    w, h = frames[0].size
    strip = Image.new("RGB", (w * len(frames), h))
    for i, frame in enumerate(frames):
        strip.paste(frame, (i * w, 0))
    strip.save(strip_path)
    save_gif(
        frames,
        gif_path,
        duration_ms=args.duration_ms,
        upscale=args.upscale,
    )

    # Save full provenance metadata alongside the images
    metadata = {
        "run_tag": run_tag,
        "timestamp": timestamp,
        "ckpt_path": str(ckpt_path.resolve()),
        "device": device,
        "num_snapshots": len(frames),
        "args": vars(args),
        "outputs": {
            "samples": str(samples_path),
            "timestep_strip": str(strip_path),
            "reverse_process_gif": str(gif_path),
        },
    }
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Run tag: {run_tag}")
    print(f"Saved samples to: {samples_path}")
    print(f"Saved {len(frames)} snapshots to: {strip_path} and {gif_path}")
    print(f"Saved metadata to: {meta_path}")
    return img


if __name__ == "__main__":
    parsed_args = apply_config_defaults(parse_args())
    run_inference(parsed_args)
