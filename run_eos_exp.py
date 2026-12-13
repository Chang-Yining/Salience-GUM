"""Run --prefix_mode eos ("<|endoftext|> <form>:") on pythia-70m, 160m, 410m (main, dev+test) with per-token surprisals."""
import datetime
import subprocess
import sys
from pathlib import Path

RUNS = [
    ("EleutherAI/pythia-70m", "main"),
    ("EleutherAI/pythia-160m", "main"),
    ("EleutherAI/pythia-410m", "main"),
]
SPLITS = ["dev", "test"]
LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)
STATUS_LOG = LOG_DIR / "eos_status.log"


def log(msg: str) -> None:
    line = f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
    print(line, flush=True)
    with STATUS_LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def main() -> None:
    log("=== eos prefix batch start ===")
    for model_repo, rev in RUNS:
        model_name = model_repo.split("/")[-1]
        for split in SPLITS:
            out_main = Path(f"results/exp3_eos/{split}/{model_name}_{rev}.parquet")
            out_tok = Path(f"results/exp3_eos/{split}/{model_name}_{rev}_tokens.parquet")
            if out_main.exists() and out_tok.exists():
                log(f"skip  {model_name} {rev} {split} eos (already exists)")
                continue
            log(f"start {model_name} {rev} {split} eos")
            cmd = [
                sys.executable,
                "run_surprisal.py",
                "--model", model_repo,
                "--exp", "exp3",
                "--revision", rev,
                "--dtype", "float32",
                "--split", split,
                "--batch_size", "16",
                "--prefix_mode", "eos",
                "--save_tokens",
            ]
            run_log = LOG_DIR / f"{model_name}_exp3_eos_{split}_{rev}.log"
            with run_log.open("w", encoding="utf-8") as lf:
                proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, text=True)
            if proc.returncode != 0:
                log(f"FAIL  {model_name} {rev} {split} eos (rc={proc.returncode}); see {run_log}")
                sys.exit(proc.returncode)
            log(f"done  {model_name} {rev} {split} eos")
    log("=== eos prefix batch end ===")


if __name__ == "__main__":
    main()
