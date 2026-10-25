"""Download the public TensorFlow mirror without an API key."""
import shutil
import urllib.error
import urllib.request

from common import DATA_PATH, load_data, run_cli

URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
MANUAL_URL = "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud"


def main():
    if DATA_PATH.exists():
        data = load_data()
        print(f"Dataset already exists: {DATA_PATH} ({len(data):,} rows)")
        return
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = DATA_PATH.with_suffix(".csv.part")
    print(f"Downloading: {URL}", flush=True)
    try:
        with urllib.request.urlopen(URL, timeout=60) as response:
            with temporary.open("wb") as output:
                shutil.copyfileobj(response, output)
        data = load_data(temporary)
        temporary.replace(DATA_PATH)
    except (OSError, ValueError, urllib.error.URLError) as exc:
        raise ValueError(
            f"Download failed: {exc}\nDownload creditcard.csv manually from "
            f"{MANUAL_URL}\nSave it to: {DATA_PATH}"
        ) from exc
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Saved: {DATA_PATH}\nRows: {len(data):,}\nBytes: {DATA_PATH.stat().st_size:,}")


if __name__ == "__main__":
    run_cli(main)
