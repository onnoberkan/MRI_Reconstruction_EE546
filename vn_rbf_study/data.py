"""Prepared-cache loading and volume-disjoint split validation."""
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


def read_split(path, data_dir):
    document = json.loads(Path(path).read_text())
    groups = [document[name] for name in ["train", "val", "test"]]
    if any(not group for group in groups):
        raise ValueError("Every split must contain at least one volume")
    flat = sum(groups, [])
    if len(flat) != len(set(flat)):
        raise ValueError("Volume overlap across splits")
    subjects = document.get("subjects", {name: Path(name).stem for name in flat})
    seen = set()
    for group in groups:
        current = {subjects[name] for name in group}
        if seen & current:
            raise ValueError("Subject overlap across splits")
        seen |= current
    for name in flat:
        if Path(name).name != name or not (Path(data_dir) / name).is_file():
            raise ValueError(f"Missing cache or invalid basename: {name}")
    return document


class KneeDataset(Dataset):
    def __init__(self, data_dir, filenames):
        self.data_dir = Path(data_dir)
        self.samples = []
        self.protocols = {}
        shared_protocol = None
        for name in filenames:
            with h5py.File(self.data_dir / name, "r") as handle:
                protocol = json.loads(handle.attrs["protocol_json"])
                if protocol["schema"] != 1:
                    raise ValueError("Unsupported prepared-cache schema")
                signature = tuple(protocol[k] for k in ["acceleration", "acs_lines", "mask_seed",
                                                        "sensitivity", "scaling", "mask_protocol",
                                                        "readout_layout_requested"])
                if shared_protocol is not None and signature != shared_protocol:
                    raise ValueError("Prepared files mix incompatible mask/preprocessing protocols")
                shared_protocol = signature
                self.protocols[name] = protocol
                self.samples.extend((name, i) for i in range(len(handle["target"])))
        if not self.samples:
            raise ValueError("No prepared sections")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        name, section = self.samples[index]
        with h5py.File(self.data_dir / name, "r") as handle:
            k = torch.from_numpy(handle["kspace"][section])
            mask = torch.from_numpy(handle["mask"][section])[None]
            return {"y": k * mask, "mask": mask,
                    "sens": torch.from_numpy(handle["sens"][section]),
                    "target": torch.from_numpy(handle["target"][section]),
                    "volume": name, "source_slice": int(handle["source_slice"][section]),
                    "scale": float(handle["scale"][section])}

    def fingerprint(self):
        return hashlib.sha256(json.dumps(self.protocols, sort_keys=True).encode()).hexdigest()


def to_device(batch, device):
    return {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
            for key, value in batch.items()}


class InMemoryKneeDataset(Dataset):
    """Cache selected sections exactly, avoiding repeated shared-filesystem reads."""
    def __init__(self, dataset):
        self.items = [dataset[i] for i in range(len(dataset))]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]
