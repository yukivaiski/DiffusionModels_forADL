import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torchvision.transforms import Compose, ToTensor, Lambda, ToPILImage, CenterCrop, Resize
from torchvision import datasets, transforms
from tqdm import tqdm
import numpy as np
from pathlib import Path
import os
from PIL import Image
from ex02_model import Unet
from ex02_diffusion import Diffusion, linear_beta_schedule
from torchvision.utils import save_image

import argparse


def parse_args():
    parser = argparse.ArgumentParser(description='Train a neural network to diffuse images')
    parser.add_argument('--batch_size', type=int, default=64, help='input batch size for training (default: 64)')
    parser.add_argument('--timesteps', type=int, default=100, help='number of timesteps for diffusion model (default: 100)')
    parser.add_argument('--epochs', type=int, default=5, help='number of epochs to train (default: 5)')
    parser.add_argument('--lr', type=float, default=0.003, help='learning rate (default: 0.003)')
    # parser.add_argument('--momentum', type=float, default=0.9, help='SGD momentum (default: 0.9)')
    parser.add_argument('--no_cuda', action='store_true', default=False, help='disables CUDA training')
    parser.add_argument('--seed', type=int, default=1234, help='random seed (default: 1)')
    parser.add_argument('--log_interval', type=int, default=100, help='how many batches to wait before logging training status')
    parser.add_argument('--save_model', action='store_true', default=False, help='For Saving the current Model')
    parser.add_argument('--run_name', type=str, default="DDPM")
    parser.add_argument('--dry_run', action='store_true', default=False, help='quickly check a single pass')
    parser.add_argument(
        "--save_dir",
        type=str,
        default="outputs/samples",
        help="Directory to save generated sample images",
    )
    parser.add_argument(
        "--ckpt_dir",
        type=str,
        default="outputs/checkpoints",
        help="Directory to save model checkpoints",
    )
    return parser.parse_args()


@torch.no_grad()
def sample_and_save_images(
    n_images,
    diffusor,
    model,
    device,
    store_path,
    image_size=32,
    channels=3,
    reverse_transform=None,
    step_stride=10,
    sample_idx=0,
    duration_ms=120,
    upscale=4,
):
    model.eval()
    out_dir = Path(store_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Start from Gaussian noise on device
    img = torch.randn((n_images, channels, image_size, image_size), device=device)
    snapshots = [(diffusor.timesteps, img.detach().cpu())] if reverse_transform is not None else None

    for t_index in reversed(range(diffusor.timesteps)):
        t = torch.full((n_images,), t_index, device=device, dtype=torch.long)
        img = diffusor.p_sample(model, img, t, t_index)

        if snapshots is not None and (t_index % step_stride == 0 or t_index == 0):
            snapshots.append((t_index, img.detach().cpu()))

    # Save final grid (x_0)
    samples_01 = (img.clamp(-1.0, 1.0) + 1.0) / 2.0
    save_image(samples_01, out_dir / "samples.png", nrow=min(n_images, 4))

    # Build strip and GIF on CPU if reverse_transform is provided
    if reverse_transform is not None and snapshots:
        frames = [tensor_to_pil(batch[sample_idx], reverse_transform) for _, batch in snapshots]

        w, h = frames[0].size
        strip = Image.new("RGB", (w * len(frames), h))
        for i, frame in enumerate(frames):
            strip.paste(frame, (i * w, 0))
        strip.save(out_dir / "timestep_strip.png")

        save_gif(frames, out_dir / "reverse_process.gif", duration_ms=duration_ms, upscale=upscale)

    return img


@torch.no_grad()
def test(model, testloader, diffusor, device, args, eval_timesteps=None):
    model.eval()
    if eval_timesteps is None:
        # Sample early, middle, and late timesteps across [0, T-1]
        last = max(diffusor.timesteps - 1, 0)
        eval_timesteps = sorted({0, last // 2, last})

    # Overall test loss (uniformly sampled t) + per-timestep loss
    total_loss = 0.0
    timestep_losses = {t_val: 0.0 for t_val in eval_timesteps}
    num_batches = 0

    for images, _ in testloader:
        images = images.to(device)
        bsz = len(images)
        num_batches += 1

        t_rand = torch.randint(0, diffusor.timesteps, (bsz,), device=device).long()
        total_loss += diffusor.p_losses(model, images, t_rand, loss_type="l2").item()

        for t_val in eval_timesteps:
            t_fixed = torch.full((bsz,), t_val, device=device, dtype=torch.long)
            timestep_losses[t_val] += diffusor.p_losses(model, images, t_fixed, loss_type="l2").item()

        if args.dry_run:
            break

    denom = max(num_batches, 1)
    avg_loss = total_loss / denom
    per_t_summary = ", ".join(
        f"t={t_val}: {timestep_losses[t_val] / denom:.4f}" for t_val in eval_timesteps
    )
    print(f"Eval Loss: {avg_loss:.6f} | {per_t_summary}")
    return avg_loss, {k: v / denom for k, v in timestep_losses.items()}


def train(model, trainloader, optimizer, diffusor, epoch, device, args):
    batch_size = args.batch_size
    timesteps = args.timesteps

    pbar = tqdm(trainloader)
    for step, (images, labels) in enumerate(pbar):

        images = images.to(device)
        optimizer.zero_grad()

        # Algorithm 1 line 3: sample t uniformly for every example in the batch
        t = torch.randint(0, timesteps, (len(images),), device=device).long()
        loss = diffusor.p_losses(model, images, t, loss_type="l2")

        loss.backward()
        optimizer.step()

        if step % args.log_interval == 0:
            print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                epoch, step * len(images), len(trainloader.dataset),
                100. * step / len(trainloader), loss.item()))
        if args.dry_run:
            break


def tensor_to_pil(img_tensor: torch.Tensor, reverse_transform) -> Image.Image:
    """Convert a single CHW tensor in [-1, 1] to a PIL Image."""
    return reverse_transform(img_tensor.detach().cpu())


def save_gif(frames, out_path, duration_ms=80, upscale=4):
    """Save a list of PIL Images as an animated GIF."""
    if not frames:
        return

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    resized = [
        f.resize((f.width * upscale, f.height * upscale), resample=Image.NEAREST) if upscale > 1 else f
        for f in frames
    ]
    resized[0].save(
        out_path,
        save_all=True,
        append_images=resized[1:],
        duration=duration_ms,
        loop=0,
    )


@torch.no_grad()
def make_forward_diffusion_gif(diffusor, x0_single, reverse_transform, out_path, step_stride=2, duration_ms=60):
    """Animate forward noising q(x_t | x_0) on a single CHW image tensor."""
    x0_batch = x0_single.unsqueeze(0).to(diffusor.device)
    noise = torch.randn_like(x0_batch)
    frames = []

    step_indices = list(range(0, diffusor.timesteps, step_stride))
    last_idx = diffusor.timesteps - 1
    if last_idx >= 0 and step_indices[-1] != last_idx:
        step_indices.append(last_idx)

    for t_val in step_indices:
        t = torch.full((1,), t_val, device=diffusor.device, dtype=torch.long)
        x_t = diffusor.q_sample(x0_batch, t, noise=noise)
        frames.append(tensor_to_pil(x_t[0], reverse_transform))

    save_gif(frames, out_path, duration_ms=duration_ms)


def run(args):
    timesteps = args.timesteps
    image_size = 32  # TODO (2.5): Adapt to new dataset
    channels = 3
    epochs = args.epochs
    batch_size = args.batch_size
    device = "cuda" if not args.no_cuda and torch.cuda.is_available() else "cpu"

    model = Unet(dim=image_size, channels=channels, dim_mults=(1, 2, 4,)).to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr)

    my_scheduler = lambda x: linear_beta_schedule(0.0001, 0.02, x)
    diffusor = Diffusion(timesteps, my_scheduler, image_size, device)

    # define image transformations (e.g. using torchvision)
    transform = Compose([
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),    # turn into torch Tensor of shape CHW, divide by 255
        transforms.Lambda(lambda t: (t * 2) - 1)   # scale data to [-1, 1] to aid diffusion process
    ])
    reverse_transform = Compose([
        Lambda(lambda t: (t.clamp(-1, 1) + 1) / 2),
        Lambda(lambda t: t.permute(1, 2, 0)),  # CHW to HWC
        Lambda(lambda t: t * 255.),
        Lambda(lambda t: t.numpy().astype(np.uint8)),
        ToPILImage(),
    ])

    dataset = datasets.CIFAR10('/proj/aimi-adl/CIFAR10/', download=True, train=True, transform=transform)
    trainset, valset = torch.utils.data.random_split(dataset, [int(len(dataset) * 0.9), len(dataset) - int(len(dataset) * 0.9)])
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True)
    valloader = DataLoader(valset, batch_size=batch_size, shuffle=False)

    # Download and load the test data
    testset = datasets.CIFAR10('/proj/aimi-adl/CIFAR10/', download=True, train=False, transform=transform)
    testloader = DataLoader(testset, batch_size=int(batch_size/2), shuffle=True)

    for epoch in range(epochs):
        train(model, trainloader, optimizer, diffusor, epoch, device, args)
        test(model, valloader, diffusor, device, args)

    test(model, testloader, diffusor, device, args)

    save_path = Path(args.save_dir)
    ckpt_dir = Path(args.ckpt_dir)

    save_path.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    stride = 1 if args.dry_run else max(1, timesteps // 15)
    samples = sample_and_save_images(
        n_images=8,
        diffusor=diffusor,
        model=model,
        device=device,
        store_path=save_path,
        image_size=image_size,
        channels=channels,
        reverse_transform=reverse_transform,
        step_stride=stride,
    )

    if args.save_model:
        torch.save(model.state_dict(), ckpt_dir / "ckpt.pt")

    if not args.dry_run:
        sample_x0, _ = testset[0]
        make_forward_diffusion_gif(
            diffusor=diffusor,
            x0_single=sample_x0,
            reverse_transform=reverse_transform,
            out_path=save_path / "forward_process.gif",
            step_stride=max(1, timesteps // 25),
            duration_ms=80,
        )


if __name__ == '__main__':
    args = parse_args()
    run(args)

