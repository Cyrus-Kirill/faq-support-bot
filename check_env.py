# diagnose_env.py
import os
from pathlib import Path
from dotenv import dotenv_values

print("cwd:", os.getcwd())
print(".env exists:", Path(".env").exists())
print(".env.example exists:", Path(".env.example").exists())

if Path(".env").exists():
    values = dotenv_values(".env")
    print("\nKey in .env:", repr(values.get("RETRIEVAL_SCORE_THRESHOLD")))
    print("All keys related to RETRIEVAL:")
    for k, v in values.items():
        if "RETRIEVAL" in k or "SCORE" in k:
            print(f"  {k!r} = {v!r}")

print("\nos.environ.get:", repr(os.environ.get("RETRIEVAL_SCORE_THRESHOLD")))

# Сырые байты первых строк .env — чтобы увидеть BOM/CRLF
if Path(".env").exists():
    raw = Path(".env").read_bytes()
    print("\nFirst 200 bytes of .env:")
    print(raw[:200])