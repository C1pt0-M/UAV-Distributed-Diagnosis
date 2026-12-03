"""Clean downloader for CMU ALFA (processed.zip) and ETH NeuroBEM (processed_data.zip)."""
import argparse
import json
import sys
import urllib.request
from pathlib import Path

OUT_ROOT = Path(r"D:\UAV-Distributed-Diagnosis\datasets")


def download_file(url: str, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    print(f"Downloading {url} -> {dst}", flush=True)
    with urllib.request.urlopen(req, timeout=60) as resp:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        last_pct = -10
        with open(tmp, "wb") as f:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if total > 0:
                    pct = int(done * 100 / total)
                    if pct >= last_pct + 10:
                        print(f"  {pct:3d}% ({done/1e6:.1f}/{total/1e6:.1f} MB)", flush=True)
                        last_pct = pct
    tmp.replace(dst)
    print(f"Saved {dst} ({dst.stat().st_size/1e6:.1f} MB)", flush=True)


def fetch_alfa():
    api_url = "https://api.figshare.com/v2/articles/12707963"
    req = urllib.request.Request(api_url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf8"))
    target = None
    for x in data.get("files", []):
        print(f"ALFA file: {x['name']} ({x['size']/1e6:.1f} MB) -> {x['download_url']}", flush=True)
        if x["name"].lower() == "processed.zip":
            target = x
    if target is None:
        raise RuntimeError("processed.zip not found in ALFA Figshare metadata")
    dst = OUT_ROOT / "alfa" / "processed.zip"
    if dst.exists() and dst.stat().st_size == target["size"]:
        print(f"Already downloaded: {dst}", flush=True)
        return
    download_file(target["download_url"], dst)


def fetch_neurobem():
    url = "https://download.ifi.uzh.ch/rpg/NeuroBEM/processed_data.zip"
    dst = OUT_ROOT / "neurobem" / "processed_data.zip"
    if dst.exists() and dst.stat().st_size > 500_000_000:
        print(f"Already downloaded: {dst}", flush=True)
        return
    download_file(url, dst)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["alfa", "neurobem"])
    args = ap.parse_args()
    if args.dataset == "alfa":
        fetch_alfa()
    else:
        fetch_neurobem()
