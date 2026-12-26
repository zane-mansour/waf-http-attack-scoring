from pathlib import Path
from urllib.request import urlopen

BASE = "https://huggingface.co/datasets/SecureAI-SE/http-attack-requests/resolve/main/data"
SPLITS = ("train", "validation", "test")
OUT = Path("data")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for split in SPLITS:
        url = f"{BASE}/{split}-00000-of-00001.parquet"
        target = OUT / f"{split}.parquet"
        if target.exists():
            print(f"exists {target}")
            continue
        with urlopen(url) as response, open(target, "wb") as handle:
            handle.write(response.read())
        print(f"wrote {target}")


if __name__ == "__main__":
    main()
