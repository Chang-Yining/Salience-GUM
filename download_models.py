"""Download models into the HF cache (with retries), so run_offline.py never needs the network."""
import argparse
import time
from huggingface_hub import snapshot_download

# Pythia step* branches store fp32 safetensors (2x the size) next to the original fp16 .bin;
# fp16 -> fp32 is exact, so the .bin gives identical weights for half the download.
WEIGHT_FILES = {"safetensors": "*.safetensors", "bin": "pytorch_model.bin"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--revisions", nargs="+", default=["main"])
    parser.add_argument("--weights", choices=WEIGHT_FILES, default="safetensors")
    parser.add_argument("--retries", type=int, default=5)
    args = parser.parse_args()

    for model in args.models:
        for revision in args.revisions:
            for attempt in range(1, args.retries + 1):
                try:
                    # configs + tokenizer files + one copy of the weights
                    snapshot_download(model, revision=revision, allow_patterns=["*.json", "*.txt", WEIGHT_FILES[args.weights]])
                    print(f"{model}@{revision}: downloaded")
                    break
                except Exception as ex:
                    print(f"{model}@{revision}: attempt {attempt} failed ({type(ex).__name__})")
                    time.sleep(30)
            else:  # no break: every attempt failed
                raise SystemExit(f"{model}@{revision}: giving up after {args.retries} attempts")
