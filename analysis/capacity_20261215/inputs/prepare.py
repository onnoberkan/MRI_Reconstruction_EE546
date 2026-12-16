"""Inspect Stanford ISMRMRD geometry and cache a small, reproducible 2D pilot.

Native 3D acquisitions: inverse FFT along fully acquired readout kx -> hybrid
(x,coil,kz,ky), THEN select spatial x sections. Never treat raw kz planes as images.
Already sectional ISMRMRD: transpose to (slice,coil,kx,ky) so the column mask
undersamples phase encoding ky, not the fully acquired readout kx.
Also accepts converted complex HDF5 kspace[slice,coil,H,W].
"""
import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from runtime import CPU_THREADS

import h5py
import numpy as np
import torch
from tqdm import tqdm

from physics import acs_sensitivities, fftnc_np, ifft2c, line_mask, stable_seed


def xml_int(node, path, default=None):
    value = node.findtext("/".join("{*}" + part for part in path.split("/")))
    return default if value is None else int(value)


def selected_sections(count, number):
    if count < 1 or number < 1:
        raise ValueError("Need positive section and selection counts")
    number = min(number, count)
    # Evenly spaced within the central half, rather than taking background ends.
    if number >= count:
        return np.arange(count)
    lower = (count - number) // 2 if number > count // 2 else count // 4
    upper = lower + number - 1 if number > count // 2 else (3 * count // 4 - 1)
    return np.unique(np.linspace(lower, upper, number).round().astype(int))


def readout_placement(heads, nx, layout="auto"):
    """Validate readout placement before allocating/reading a whole volume.

    Stanford's reference reader puts a full-width row directly in the grid.
    Legacy files can leave center_sample at zero. Do not mistake that case for
    an oversampled readout, and never fix actual oversampling by discarding data.
    """
    if layout not in {"auto", "header", "full-row"}:
        raise ValueError(f"Unknown readout layout: {layout}")
    fields = {name: heads[name].astype(np.int64) for name in
              ["number_of_samples", "center_sample", "discard_pre", "discard_post"]}
    ns, center, pre, post = [fields[name] for name in fields]
    summary = {"encoded_x": nx, **{name: np.unique(value).tolist() for name, value in fields.items()}}
    if np.any(ns <= 0) or np.any(pre + post >= ns):
        raise ValueError(f"Invalid readout lengths/discards: {json.dumps(summary)}")
    full_rows = bool(np.all((ns == nx) & (pre == 0) & (post == 0)))
    legacy_zero_center = full_rows and bool(np.all(center == 0))
    if layout == "full-row" or (layout == "auto" and legacy_zero_center):
        if not full_rows:
            raise ValueError("full-row requires number_of_samples == encoded_x and zero discards; "
                             f"no samples will be cropped: {json.dumps(summary)}")
        start = np.zeros_like(ns)
        resolved = "full-row (legacy zero center_sample)" if legacy_zero_center else "full-row (explicit)"
    else:
        start = nx // 2 - center
        resolved = "header center_sample"
    hi = ns - post
    if np.any(start + pre < 0) or np.any(start + hi > nx):
        raise ValueError("Readout metadata does not fit the encoded grid: " + json.dumps(summary) +
                         ". If these are full-width Stanford rows, --readout-layout full-row "
                         "uses the reference reader's direct row placement. It rejects "
                         "oversampled or discarded readouts instead of cropping them.")
    return start, pre, hi, resolved, summary


def load_ismrmrd(path, readout_layout="auto"):
    """Read documented ISMRMRD HDF5 fields without an ismrmrd/compiled dependency."""
    with h5py.File(path, "r") as handle:
        root = ET.fromstring(handle["dataset/xml"][0])
        encodings = root.findall("{*}encoding")
        if len(encodings) != 1:
            raise ValueError("Only a single Cartesian encoding is supported")
        enc = encodings[0]
        trajectory = enc.findtext("{*}trajectory", default="cartesian")
        if trajectory.lower() != "cartesian":
            raise ValueError(f"Unsupported trajectory: {trajectory}")
        nx = xml_int(enc, "encodedSpace/matrixSize/x")
        ny = xml_int(enc, "encodedSpace/matrixSize/y")
        nz = xml_int(enc, "encodedSpace/matrixSize/z", 1)
        records = handle["dataset/data"]
        heads = records.fields("head")[:]
        flags = heads["flags"].astype(np.uint64)
        # ISMRMRD flags are numbered from 1: noise, calibration-only, navigator,
        # phase-correction, HP-feedback and dummy scans are not imaging rows.
        skip_flags = sum(1 << (bit - 1) for bit in [19, 20, 23, 24, 26, 27, 28, 29, 30, 31])
        good = (flags & np.uint64(skip_flags)) == 0
        counters = heads["idx"]
        for field in ["contrast", "phase", "repetition", "set", "average"]:
            values = np.unique(counters[field][good])
            if len(values) != 1:
                raise ValueError(f"Multiple {field} values {values.tolist()}; select one acquisition "
                                 "before this pilot instead of silently mixing them")
        good &= heads["encoding_space_ref"] == 0
        if not good.any():
            raise ValueError("No supported imaging acquisitions")
        if np.any(flags[good] & np.uint64(1 << 21)):
            raise ValueError("Reverse-readout acquisitions require explicit reorientation; unsupported in this pilot")
        compression_bits = sum(1 << (bit - 1) for bit in [53, 54, 55, 56])
        if np.any(flags[good] & np.uint64(compression_bits)):
            raise ValueError("Compressed acquisitions must be decoded before preparation")
        if np.any(heads["trajectory_dimensions"][good] != 0):
            raise ValueError("Non-Cartesian trajectories are not supported")
        ncoils = np.unique(heads["active_channels"][good])
        if len(ncoils) != 1:
            raise ValueError("Coil count changes within the acquisition")
        ncoils = int(ncoils[0])
        good_indices = np.flatnonzero(good)
        starts, lows, highs, resolved_layout, readout_summary = readout_placement(
            heads[good], nx, readout_layout)
        slice_values = np.unique(counters["slice"][good])
        ky_values = counters["kspace_encode_step_1"]
        kz_values = counters["kspace_encode_step_2"]
        true_3d = nz > 1 and int(kz_values[good].max()) > 0
        if true_3d and len(slice_values) != 1:
            raise ValueError("Multiple 3D slabs are unsupported; select one slab first")
        if not true_3d and int(kz_values[good].max()) != 0:
            raise ValueError("Header and kz indices disagree")
        if nz > 1 and not true_3d:
            raise ValueError("Header claims a 3D encoding but contains only one kz plane")
        sections = nz if true_3d else len(slice_values)
        mapping = {int(value): i for i, value in enumerate(slice_values)}
        size_gib = sections * ncoils * ny * nx * 8 / 2**30
        if size_gib > 12:
            raise ValueError(f"Volume would require {size_gib:.1f} GiB before FFT temporaries; "
                             "this compact converter is limited to 12 GiB")
        print(json.dumps({"source": str(path), "encoded_xyz": [nx, ny, nz],
                          "coils": ncoils, "slice_count": len(slice_values),
                          "slice_range": [int(slice_values.min()), int(slice_values.max())],
                          "native_3d": true_3d, "complex_array_gib": size_gib,
                          "readout_layout": resolved_layout, "readout_metadata": readout_summary}), flush=True)
        grid = np.zeros((sections, ncoils, ny, nx), np.complex64)
        counts = np.zeros((sections, ny, nx), np.uint16)
        parameters = {}
        for tag in ["userParameterLong", "userParameterDouble"]:
            for item in root.findall(f"{{*}}userParameters/{{*}}{tag}"):
                parameters[item.findtext("{*}name")] = float(item.findtext("{*}value"))
        chop_y = 1 - int(parameters.get("ChopY", 1))
        chop_z = 1 - int(parameters.get("ChopZ", 1))
        for row, index in enumerate(tqdm(good_indices, desc=path.name)):
            head = heads[index]
            ky, kz = int(ky_values[index]), int(kz_values[index])
            section = kz if true_3d else mapping[int(counters["slice"][index])]
            if not (0 <= ky < ny and 0 <= section < sections):
                raise ValueError("Acquisition index outside encoded matrix; refusing to discard data")
            nsamples = int(head["number_of_samples"])
            raw = records[int(index)]["data"]
            data = np.asarray(raw).view(np.complex64).reshape(ncoils, nsamples)
            start, lo, hi = int(starts[row]), int(lows[row]), int(highs[row])
            if true_3d and (start + lo != 0 or start + hi != nx):
                raise ValueError("Hybrid conversion requires fully acquired readouts")
            sign = (-1) ** (ky * chop_y + kz * chop_z)
            grid[section, :, ky, start + lo:start + hi] += data[:, lo:hi] * sign
            counts[section, ky, start + lo:start + hi] += 1
        support = counts > 0
        grid /= np.maximum(counts[:, None], 1)
        if true_3d:
            # Every acquired (kz,ky) row must span the entire readout dimension.
            if not np.all(support == support[..., :1]):
                raise ValueError("Sampling support changes across readout; hybrid slicing is invalid")
            grid = fftnc_np(grid, (-1,), inverse=True).transpose(3, 1, 0, 2).copy()
            support = np.broadcast_to(support[:, :, 0][None],
                                      (nx, nz, ny)).copy()
            geometry = "hybrid spatial-x sections; 2D k-space axes=(kz,ky)"
        else:
            grid = grid.transpose(0, 1, 3, 2).copy()
            support = support.transpose(0, 2, 1).copy()
            geometry = "header-sectional; transposed 2D k-space axes=(kx,ky); mask along ky"
        info = {"geometry": geometry, "source_format": "ISMRMRD", "encoded_xyz": [nx, ny, nz],
                "readout_layout": resolved_layout, "readout_metadata": readout_summary,
                "chop_y": chop_y, "chop_z": chop_z,
                "duplicate_rows_averaged": bool(np.any(counts > 1)),
                "prewhitening": "none", "source_file": path.name}
        return grid, support, info


def load_volume(path, readout_layout="auto"):
    with h5py.File(path, "r") as handle:
        if "kspace" in handle:
            kspace = handle["kspace"][:]
            if kspace.ndim != 4 or not np.iscomplexobj(kspace):
                raise ValueError("Converted kspace must be complex [slice,coil,H,W]")
            support = (handle["acquisition_support"][:] if "acquisition_support" in handle
                       else np.any(np.abs(kspace) > 0, axis=1))
            return kspace.astype(np.complex64), support.astype(bool), {
                "geometry": "preconverted sections; axes supplied by source converter",
                "source_format": "converted HDF5", "source_file": path.name,
                "sampling_axis": "last axis, assumed phase encode; verify source convention",
                "support_note": "explicit acquisition_support or inferred from nonzero coil samples"}
    return load_ismrmrd(path, readout_layout)


def prepare_one(path, output_dir, slices=24, acceleration=4, acs_lines=24, seed=0,
                readout_layout="auto"):
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / path.name
    if output.exists():
        raise FileExistsError(f"{output} already exists. Use a new cache directory for a new protocol.")
    grid, support, info = load_volume(path, readout_layout)
    indices = selected_sections(len(grid), slices)
    digest = hashlib.sha256()
    with path.open("rb") as source_handle:
        for chunk in iter(lambda: source_handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    info.update({"schema": 1, "source_sections": len(grid), "selected_indices": indices.tolist(),
                 "readout_layout_requested": readout_layout,
                 "requested_sections": slices, "source_sha256": digest.hexdigest(),
                 "acceleration": acceleration, "acs_lines": acs_lines, "mask_seed": seed,
                 "sensitivity": "fixed ACS coil images divided by RSS; not ESPIRiT",
                 "scaling": "per-section acquired zero-filled RSS 99th percentile",
                 "mask_protocol": "fixed random columns per section, all ACS columns; intersect native support"})
    partial = output.with_suffix(".h5.part")
    with h5py.File(partial, "w") as out:
        shape = (len(indices),) + grid.shape[1:]
        for name in ["kspace", "sens"]:
            out.create_dataset(name, shape, dtype=np.complex64, chunks=(1,) + shape[1:])
        image_shape = (len(indices),) + grid.shape[-2:]
        out.create_dataset("target", image_shape, dtype=np.float32)
        out.create_dataset("mask", image_shape, dtype=bool)
        out.create_dataset("scale", (len(indices),), dtype=np.float32)
        out.create_dataset("source_slice", data=indices)
        effective = []
        for dest, source in enumerate(indices):
            k = torch.from_numpy(grid[source].copy())
            if not torch.isfinite(k).all() or k.abs().max() == 0:
                raise ValueError(f"Empty/non-finite section: {source}")
            mask_columns = line_mask(k.shape[-1], acceleration, acs_lines,
                                     stable_seed(f"{path.stem}:{source}", seed))
            mask = torch.from_numpy(support[source] & mask_columns[None, :])
            measured = k * mask
            zf_rss = ifft2c(measured).abs().square().sum(0).sqrt()
            scale = float(torch.quantile(zf_rss, 0.99).clamp_min(1e-12))
            sens = acs_sensitivities(measured, acs_lines)
            target = ifft2c(k).abs().square().sum(0).sqrt() / scale
            out["kspace"][dest] = k.numpy() / scale
            out["sens"][dest] = sens.numpy()
            out["target"][dest] = target.numpy()
            out["mask"][dest] = mask.numpy()
            out["scale"][dest] = scale
            effective.append(float(support[source].sum() / max(int(mask.sum()), 1)))
        info["effective_acceleration_relative_to_native_support"] = effective
        out.attrs["protocol_json"] = json.dumps(info, sort_keys=True)
        out.attrs["subject_id"] = path.stem
    partial.rename(output)
    output.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"Prepared {output}: {len(indices)} sections; {info['geometry']}", flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="One .h5 file or directory")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--slices", type=int, default=24)
    parser.add_argument("--acceleration", type=float, default=4)
    parser.add_argument("--acs-lines", type=int, default=24)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--readout-layout", choices=["auto", "header", "full-row"], default="auto",
                        help="auto handles legacy full-width Stanford rows with center_sample=0; "
                             "full-row explicitly uses direct placement with no cropping")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip only caches whose saved protocol and source checksum match")
    args = parser.parse_args()
    torch.set_num_threads(CPU_THREADS)
    files = sorted(args.input.glob("*.h5")) if args.input.is_dir() else [args.input]
    if not files:
        parser.error("No .h5 files found")
    for path in files:
        existing = args.output_dir / path.name
        if args.skip_existing and existing.exists():
            with h5py.File(existing, "r") as handle:
                saved = json.loads(handle.attrs["protocol_json"])
            expected = {"acceleration": args.acceleration, "acs_lines": args.acs_lines,
                        "mask_seed": args.seed, "requested_sections": args.slices,
                        "readout_layout_requested": args.readout_layout}
            digest = hashlib.sha256()
            with path.open("rb") as source_handle:
                for chunk in iter(lambda: source_handle.read(8 * 1024 * 1024), b""):
                    digest.update(chunk)
            if any(saved.get(k) != v for k, v in expected.items()) or saved.get("source_sha256") != digest.hexdigest():
                raise ValueError(f"Existing cache has a different protocol/source: {existing}")
            print(f"Validated existing cache: {existing}")
            continue
        prepare_one(path, args.output_dir, args.slices, args.acceleration, args.acs_lines,
                    args.seed, args.readout_layout)


if __name__ == "__main__":
    main()
