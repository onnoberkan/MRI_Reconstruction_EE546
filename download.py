"""Download ISMRMRD HDF5 volumes from the documented mridata endpoint.

Downloads are explicit, resumable, and validated; HTML/error pages are rejected.
No fastMRI data or checkpoints are downloaded by this project.
"""
import argparse
import hashlib
import json
from pathlib import Path
import uuid as uuidlib

import h5py
import requests
from tqdm import tqdm

HDF5_MAGIC = b"\x89HDF\r\n\x1a\n"


def download(uuid, output_dir, base_url="https://mridata.org/download"):
    uuid = str(uuidlib.UUID(uuid))
    output_dir.mkdir(parents=True, exist_ok=True)
    final = output_dir / f"{uuid}.h5"
    partial = final.with_suffix(".h5.part")
    if final.exists():
        if h5py.is_hdf5(final):
            print(f"Already present: {final}")
            return
        raise ValueError(f"Existing file is not HDF5: {final}; move it aside manually")
    offset = partial.stat().st_size if partial.exists() else 0
    if offset:
        with partial.open("rb") as handle:
            if handle.read(8) != HDF5_MAGIC:
                raise ValueError(f"Invalid partial file: {partial}; move it aside manually")
    url = f"{base_url.rstrip('/')}/{uuid}"
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    try:
        with requests.get(url, headers=headers, stream=True, timeout=(20, 120)) as response:
            response.raise_for_status()
            if response.status_code == 206:
                content_range = response.headers.get("Content-Range", "")
                if not content_range.startswith(f"bytes {offset}-"):
                    raise ValueError(f"Unexpected Content-Range: {content_range}")
            else:
                offset = 0  # Server ignored Range: restart instead of appending twice.
            chunks = response.iter_content(chunk_size=1024 * 1024)
            first = next((chunk for chunk in chunks if chunk), b"")
            if offset == 0 and not first.startswith(HDF5_MAGIC):
                raise ValueError("Server did not return an HDF5 file (possibly an HTML error page)")
            expected = int(response.headers.get("Content-Length", 0))
            received = 0
            with partial.open("ab" if offset else "wb") as handle:
                with tqdm(total=(offset + expected) if expected else None,
                          initial=offset, unit="B", unit_scale=True, desc=uuid) as progress:
                    handle.write(first)
                    received += len(first)
                    progress.update(len(first))
                    for chunk in chunks:
                        if chunk:
                            handle.write(chunk)
                            received += len(chunk)
                            progress.update(len(chunk))
            if expected and received != expected:
                raise ValueError(f"Incomplete transfer: expected {expected}, received {received}")
        with h5py.File(partial, "r") as handle:
            if "dataset/data" not in handle and "kspace" not in handle:
                raise ValueError("HDF5 file lacks ISMRMRD acquisition data or kspace")
        digest = hashlib.sha256()
        with partial.open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        partial.rename(final)
        final.with_suffix(".download.json").write_text(json.dumps({
            "url": url, "uuid": uuid, "bytes": final.stat().st_size,
            "sha256": digest.hexdigest(), "checksum_note": "Locally computed; not a publisher checksum"
        }, indent=2) + "\n")
        print(f"Validated {final}")
    except requests.RequestException as exc:
        raise SystemExit(f"Download failed: {exc}\nPartial data retained. Retry the same command. "
                         "If the endpoint is unavailable, use the documented mridata CLI or website; "
                         "do not rename HTML pages as .h5.") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--uuid")
    group.add_argument("--uuid-file", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-url", default="https://mridata.org/download")
    args = parser.parse_args()
    uuids = [args.uuid] if args.uuid else [line.strip() for line in args.uuid_file.read_text().splitlines()
                                          if line.strip() and not line.startswith("#")]
    for uuid in uuids:
        download(uuid, args.output_dir, args.base_url)


if __name__ == "__main__":
    main()
