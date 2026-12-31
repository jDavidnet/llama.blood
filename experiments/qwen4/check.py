"""Run it in the folder with the model files.
check.py weights         compare the SHA-256 of the three shards with model.json
check.py tokens [FLAG]   generate 256 tokens twice and compare them with llama.cpp's in expected.json. FLAG is --qwen4 or --chonk.
"""
import hashlib, json, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
files = json.loads((HERE / "model.json").read_text())["sha256"]


def weights():
    for name, want in files.items():
        with open(name, "rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != want:
                sys.exit(f"{name} is not the expected file")
        print(name, "ok")


def tokens(flag="--qwen4"):
    want = json.loads((HERE / "expected.json").read_text())
    n = len(want["tokens"])
    cmd = [HERE.parents[1] / "blood_cpp.exe", "generate", next(iter(files)), flag, "--repeat", "--json", "--ignore-eos",
           "-n", str(n), "--prompt", want["prompt"]]
    run = subprocess.run(cmd, stdout=subprocess.PIPE, creationflags=subprocess.CREATE_NO_WINDOW, check=True)
    rows = [json.loads(line) for line in run.stdout.splitlines()]
    if len(rows) != 2:
        sys.exit(f"{len(rows)} results, want 2")
    for i, row in enumerate(rows):
        if row["prompt_ids"] != want["prompt_ids"]:
            sys.exit("the prompt tokens differ")
        same = next((j for j, (a, b) in enumerate(zip(row["tokens"], want["tokens"])) if a != b), min(n, len(row["tokens"])))
        print(f"request {i + 1}: {same}/{n} tokens match, {(len(row['tokens']) - 1) * 1000 / row['decode_ms']:.1f} tok/s")
        if row["tokens"] != want["tokens"]:
            sys.exit(1)


match sys.argv[1:]:
    case ["weights"]: weights()
    case ["tokens"]: tokens()
    case ["tokens", flag]: tokens(flag)
    case _: sys.exit(__doc__)
