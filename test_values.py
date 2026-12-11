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

if "expected" in q_data or "output" in q_data or "x_t" in q_data:
    ref_key = next(k for k in ("expected", "output", "x_t") if k in q_data)
    print("Matches reference:", torch.allclose(out.cpu(), q_data[ref_key], atol=1e-5))
else:
    print("q_sample output shape:", out.shape, "min/max:", out.min().item(), out.max().item())
