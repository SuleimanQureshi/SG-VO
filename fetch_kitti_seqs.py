"""
Selectively download KITTI Odometry sequences via HTTP range requests.
Reads the ZIP central directory without downloading the full 65 GB file,
then fetches only the sequences we need (00-10 by default).
"""
import zipfile
import os
import time
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

URL = "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_color.zip"
DEST = "/home/administrator/data/kitti"
TARGET_SEQS = {f"{i:02d}" for i in range(11)}  # 00–10


def make_session():
    s = requests.Session()
    retry = Retry(total=10, backoff_factor=2, status_forcelist=[500, 502, 503, 504])
    s.mount("https://", HTTPAdapter(max_retries=retry))
    return s


SESSION = make_session()


class RangeFile:
    """Seekable file-like object backed by HTTP range requests with retries."""

    def __init__(self, url):
        self.url = url
        self.pos = 0
        r = SESSION.head(url)
        self.size = int(r.headers["Content-Length"])
        print(f"Remote file size: {self.size / 1e9:.1f} GB", flush=True)

    def _fetch(self, start, end, attempt=0):
        try:
            r = SESSION.get(self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=60)
            r.raise_for_status()
            return r.content
        except Exception as e:
            if attempt >= 8:
                raise
            wait = 2 ** attempt
            print(f"  Retry {attempt+1}/8 after {wait}s ({e})", flush=True)
            time.sleep(wait)
            return self._fetch(start, end, attempt + 1)

    def read(self, size=-1):
        if self.pos >= self.size:
            return b""
        end = (self.size - 1) if size < 0 else min(self.pos + size - 1, self.size - 1)
        data = self._fetch(self.pos, end)
        self.pos += len(data)
        return data

    def seek(self, offset, whence=0):
        if whence == 0:
            self.pos = offset
        elif whence == 1:
            self.pos += offset
        elif whence == 2:
            self.pos = self.size + offset

    def tell(self):
        return self.pos

    def seekable(self):
        return True

    def readable(self):
        return True


def want(name):
    """Return True if this zip entry is in a target sequence directory."""
    parts = name.replace("\\", "/").split("/")
    # Expect: dataset/sequences/NN/... or sequences/NN/...
    for i, part in enumerate(parts):
        if part == "sequences" and i + 1 < len(parts):
            seq = parts[i + 1]
            return seq in TARGET_SEQS
    return False


def main():
    print("Opening remote ZIP central directory via range requests...", flush=True)
    rf = RangeFile(URL)
    zf = zipfile.ZipFile(rf)

    entries = [e for e in zf.infolist() if not e.filename.endswith("/") and want(e.filename)]
    total = len(entries)
    print(f"Found {total} files to extract across sequences {sorted(TARGET_SEQS)}", flush=True)

    extracted = 0
    skipped = 0
    total_bytes = 0
    for entry in entries:
        out_path = os.path.join(DEST, entry.filename)
        if os.path.exists(out_path) and os.path.getsize(out_path) == entry.file_size:
            skipped += 1
            continue
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with zf.open(entry) as src, open(out_path, "wb") as dst:
            data = src.read()
            dst.write(data)
            total_bytes += len(data)
        extracted += 1
        if extracted % 200 == 0 or extracted == total:
            print(f"  {extracted}/{total} new files ({skipped} skipped), {total_bytes/1e9:.2f} GB written", flush=True)

    print(f"Done. Extracted {extracted} files ({total_bytes/1e9:.2f} GB).", flush=True)


if __name__ == "__main__":
    main()
