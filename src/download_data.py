"""Download the SKAB dataset from GitHub into data/original/.

The repository already contains a copy of the data, so you only need this
script if data/original/ is empty or you want a fresh copy.

    python -m src.download_data

Source: https://github.com/waico/SKAB (licence: GPL-3.0)
"""
from urllib.request import urlopen

from src import config

BASE = config.RAW_BASE_URL
FILES = (
    ["anomaly-free/anomaly-free.csv"]
    + [f"valve1/{i}.csv" for i in range(16)]
    + [f"valve2/{i}.csv" for i in range(4)]
    + [f"other/{i}.csv" for i in range(1, 15)]
)
DATA_DIR = config.DATA_DIR


def main() -> None:
    for name in FILES:
        target = DATA_DIR / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(BASE + name) as response:
            target.write_bytes(response.read())
        print(f"downloaded {name}")
    print(f"Done: {len(FILES)} files in {DATA_DIR}")


if __name__ == "__main__":
    main()
