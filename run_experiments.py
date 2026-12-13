import csv
import itertools
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

# Fixed hyperparameters across all runs
FIXED_LR = 0.0005
FIXED_EPOCHS = 10
FIXED_BATCH_SIZE = 64
SEED = 1234

# Hyperparameter grid to compare
GRID = {
    "schedule": ["cosine", "linear", "sigmoid"],
    "timesteps": [250, 500, 1000],
    "guided_diff": [True, False],
    "guidance_factor": [5.0],
    "loss_type": ["l2"],
}


def build_configs():
    configs = []
    for schedule, timesteps, guided, loss_type in itertools.product(
        GRID["schedule"],
        GRID["timesteps"],
        GRID["guided_diff"],
        GRID["loss_type"],
    ):
        gf_list = GRID["guidance_factor"] if guided else [None]
        for gf in gf_list:
            configs.append(
                {
                    "schedule": schedule,
                    "timesteps": timesteps,
                    "guided_diff": guided,
                    "guidance_factor": gf,
                    "loss_type": loss_type,
                }
            )
    return configs


def format_run_name(cfg: dict) -> str:
    mode = f"cfg_w{cfg['guidance_factor']}" if cfg["guided_diff"] else "uncond"
    return f"{cfg['schedule']}_T{cfg['timesteps']}_{mode}_{cfg['loss_type']}_lr{FIXED_LR}_ep{FIXED_EPOCHS}"


def main():
    sweep_id = datetime.now().strftime("sweep_%Y%m%d_%H%M%S")
    base_save_dir = Path("outputs") / sweep_id / "samples"
    base_ckpt_dir = Path("outputs") / sweep_id / "checkpoints"
    base_save_dir.mkdir(parents=True, exist_ok=True)
    base_ckpt_dir.mkdir(parents=True, exist_ok=True)

    configs = build_configs()
    print(f"Starting {len(configs)} experiments in outputs/{sweep_id}/")

    summary_rows = []
    for idx, cfg in enumerate(configs, start=1):
        run_name = format_run_name(cfg)
        print(f"\n[{idx}/{len(configs)}] Running: {run_name}")

        cmd = [
            sys.executable,
            "ex02_main.py",
            "--run_name", run_name,
            "--save_dir", str(base_save_dir),
            "--ckpt_dir", str(base_ckpt_dir),
            "--lr", str(FIXED_LR),
            "--epochs", str(FIXED_EPOCHS),
            "--batch_size", str(FIXED_BATCH_SIZE),
            "--seed", str(SEED),
            "--schedule", cfg["schedule"],
            "--timesteps", str(cfg["timesteps"]),
            "--loss_type", cfg["loss_type"],
            "--save_model",
        ]
        if cfg["guided_diff"]:
            cmd.append("--guided_diff")
            cmd.extend(["--guidance_factor", str(cfg["guidance_factor"])])

        result = subprocess.run(cmd)

        run_sample_dir = base_save_dir / run_name
        run_ckpt_file = base_ckpt_dir / run_name / "ckpt.pt"
        metrics_file = run_sample_dir / "metrics.json"

        metrics = {}
        if metrics_file.exists():
            with open(metrics_file) as f:
                metrics = json.load(f)

        summary_rows.append(
            {
                "run_name": run_name,
                "status": "ok" if result.returncode == 0 else f"failed({result.returncode})",
                "schedule": cfg["schedule"],
                "timesteps": cfg["timesteps"],
                "guided_diff": cfg["guided_diff"],
                "guidance_factor": cfg["guidance_factor"],
                "loss_type": cfg["loss_type"],
                "lr": FIXED_LR,
                "epochs": FIXED_EPOCHS,
                "final_train_loss": metrics.get("final_train_loss"),
                "final_val_loss": metrics.get("final_val_loss"),
                "test_loss": metrics.get("test_loss"),
                "samples_path": str(run_sample_dir / "samples.png"),
                "ckpt_path": str(run_ckpt_file),
            }
        )

        # Write summary after every run so partial progress is always saved
        summary_csv = Path("outputs") / sweep_id / "summary.csv"
        with open(summary_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)

    print(f"\nSweep complete. Summary saved to outputs/{sweep_id}/summary.csv")


if __name__ == "__main__":
    main()
