import torch
from ex02_diffusion import Diffusion, linear_beta_schedule

tv = torch.load("ex02_test_values.pt", map_location="cpu")
q_data = tv["q_sample"]

device = "cuda" if torch.cuda.is_available() else "cpu"

timesteps = q_data["timesteps"]
x_zero = q_data["x_zero"].to(device)
t = q_data["t"].to(device)
noise = q_data["noise"].to(device) if "noise" in q_data else None

diff = Diffusion(timesteps, lambda x: linear_beta_schedule(0.0001, 0.02, x), x_zero.shape[-1], device=device)
out = diff.q_sample(x_zero, t, noise=noise)

# Sanity checks on q_sample behavior
assert out.shape == x_zero.shape and out.device.type == torch.device(device).type
assert not torch.isnan(out).any() and not torch.isinf(out).any()

t_zero = torch.zeros_like(t)
out_t0 = diff.q_sample(x_zero, t_zero, noise=noise)
print("t=0 max diff from x_zero:", (out_t0 - x_zero).abs().max().item())

t_last = torch.full_like(t, timesteps - 1)
out_t_last = diff.q_sample(x_zero, t_last, noise=noise)
print("t=T-1 mean / std:", out_t_last.mean().item(), out_t_last.std().item())

if "expected" in q_data or "output" in q_data or "x_t" in q_data:
    ref_key = next(k for k in ("expected", "output", "x_t") if k in q_data)
    print("Matches reference:", torch.allclose(out.cpu(), q_data[ref_key], atol=1e-5))
else:
    print("q_sample output shape:", out.shape, "min/max:", out.min().item(), out.max().item())
