"""Numerical invariants and real-format fixtures. No downloaded MRI data needed."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import KneeDataset, read_split
from models import PilotVarNet, count_parameters
from physics import (acs_sensitivities, expand, fft2c, fftnc_np, ifft2c,
                     line_mask, reduce, rss)
from prepare import load_ismrmrd, prepare_one, readout_placement


def synthetic_volume(sections=4, size=32, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[-1:1:complex(size), -1:1:complex(size)]
    maps = np.stack([np.exp(0.2j * xx) * (1 + 0.2 * xx),
                     np.exp(-0.3j * yy) * (1 - 0.2 * xx)]).astype(np.complex64)
    maps /= np.sqrt(np.sum(np.abs(maps) ** 2, axis=0))
    images = []
    for index in range(sections):
        x0, y0 = rng.uniform(-0.15, 0.15, size=2)
        image = np.exp(-5 * ((xx - x0) ** 2 + (yy - y0) ** 2))
        image += 0.5 * (((xx + 0.3) / 0.15) ** 2 + ((yy - 0.2) / 0.3) ** 2 < 1)
        image *= 1 + 0.05 * index
        images.append(maps * image[None] * np.exp(0.2j * xx))
    return fftnc_np(np.stack(images), (-2, -1))


def write_converted(path, seed=0, size=32):
    k = synthetic_volume(size=size, seed=seed)
    with h5py.File(path, "w") as handle:
        handle["kspace"] = k
        handle["acquisition_support"] = np.ones((len(k), size, size), dtype=bool)
    return k


def write_raw_fixture(path, native_3d=True):
    """A minimal but layout-correct ISMRMRD acquisition HDF5 file."""
    nx, ny, nz, nc = 16, 32, (16 if native_3d else 1), 2
    slices = 1 if native_3d else 4
    rng = np.random.default_rng(7)
    expected = (rng.normal(size=(max(nz, slices), nc, ny, nx)) +
                1j * rng.normal(size=(max(nz, slices), nc, ny, nx))).astype(np.complex64)
    index_dtype = np.dtype([(name, "<u2") for name in ["kspace_encode_step_1", "kspace_encode_step_2",
                                                     "slice", "contrast", "phase", "repetition", "set", "average"]])
    head_dtype = np.dtype([("flags", "<u8"), ("active_channels", "<u2"), ("encoding_space_ref", "<u2"),
                           ("trajectory_dimensions", "<u2"), ("number_of_samples", "<u2"),
                           ("center_sample", "<u2"), ("discard_pre", "<u2"), ("discard_post", "<u2"),
                           ("idx", index_dtype)])
    dtype = np.dtype([("head", head_dtype), ("data", h5py.vlen_dtype(np.dtype("<f4")))])
    records = np.zeros(max(nz, slices) * ny, dtype=dtype)
    for section in range(max(nz, slices)):
        for ky in range(ny):
            i = section * ny + ky
            records[i]["head"]["active_channels"] = nc
            records[i]["head"]["number_of_samples"] = nx
            records[i]["head"]["center_sample"] = nx // 2
            records[i]["head"]["idx"]["kspace_encode_step_1"] = ky
            records[i]["head"]["idx"]["kspace_encode_step_2"] = section if native_3d else 0
            records[i]["head"]["idx"]["slice"] = 0 if native_3d else section
            records[i]["data"] = expected[section, :, ky, :].reshape(-1).view(np.float32)
    xml = f'''<ismrmrdHeader xmlns="http://www.ismrm.org/ISMRMRD">
      <encoding><encodedSpace><matrixSize><x>{nx}</x><y>{ny}</y><z>{nz}</z></matrixSize>
      </encodedSpace><trajectory>cartesian</trajectory></encoding></ismrmrdHeader>'''
    with h5py.File(path, "w") as handle:
        handle["dataset/xml"] = np.array([xml.encode()])
        handle["dataset/data"] = records
    return expected


class CoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_fft_and_projection(self):
        k = torch.from_numpy(synthetic_volume())
        torch.testing.assert_close(fft2c(ifft2c(k)), k, rtol=1e-4, atol=1e-5)
        sens = acs_sensitivities(k, 4)
        image = torch.randn(4, 32, 32, dtype=torch.complex64)
        torch.testing.assert_close(reduce(expand(image, sens), sens), image, rtol=1e-4, atol=1e-5)
        projected = expand(reduce(k, sens), sens)
        torch.testing.assert_close(expand(reduce(projected, sens), sens), projected, rtol=1e-4, atol=1e-5)

    def test_mask_has_exact_count_and_acs(self):
        mask = line_mask(320, 4, 24, 7)
        self.assertEqual(int(mask.sum()), 80)
        self.assertTrue(mask[148:172].all())
        np.testing.assert_array_equal(mask, line_mask(320, 4, 24, 7))
        with self.assertRaises(ValueError):
            line_mask(32, 4, 24, 0)

    def test_dilation_changes_context_without_changing_parameters(self):
        torch.manual_seed(3)
        local = PilotVarNet("local", unet_width=2)
        torch.manual_seed(3)
        dilated = PilotVarNet("dilated", unet_width=2)
        self.assertEqual(count_parameters(local), count_parameters(dilated))
        for (name_a, a), (name_b, b) in zip(local.named_parameters(), dilated.named_parameters()):
            self.assertEqual(name_a, name_b)
            torch.testing.assert_close(a, b)
        unet = PilotVarNet("unet", unet_width=8)
        matched = PilotVarNet("local", unet_width=8)
        self.assertLess(abs(count_parameters(matched) / count_parameters(unet) - 1), 0.02)

    def test_all_models_have_finite_gradients_on_odd_shapes(self):
        sens = torch.ones(1, 2, 33, 35, dtype=torch.complex64) / np.sqrt(2)
        target = torch.rand(1, 33, 35)
        k = expand(target.to(torch.complex64), sens)
        mask = torch.zeros(1, 1, 33, 35, dtype=torch.bool)
        mask[..., ::4] = True
        for kind in ["local", "dilated", "unet"]:
            model = PilotVarNet(kind, unet_width=2)
            output = model(k * mask, mask, sens)
            self.assertEqual(output.shape, target.shape)
            (output - target).square().mean().backward()
            gradients = [p.grad for p in model.parameters()]
            self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in gradients))
            self.assertGreater(float(sum(g.abs().sum() for g in gradients)), 0)

    def test_native_3d_uses_spatial_readout_sections(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "raw.h5"
            expected = write_raw_fixture(path)
            actual, support, info = load_ismrmrd(path)
            wanted = fftnc_np(expected, (-1,), inverse=True).transpose(3, 1, 0, 2)
            np.testing.assert_allclose(actual, wanted, atol=1e-6)
            self.assertEqual(actual.shape, (16, 2, 16, 32))
            self.assertTrue(support.all())
            self.assertIn("hybrid", info["geometry"])

    def test_header_sectional_data_does_not_get_extra_slice_fft(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "raw.h5"
            expected = write_raw_fixture(path, native_3d=False)
            actual, support, info = load_ismrmrd(path)
            np.testing.assert_array_equal(actual, expected.transpose(0, 1, 3, 2))
            self.assertEqual(actual.shape[-1], 32)  # phase encoding ky, not readout kx=16
            self.assertIn("header-sectional", info["geometry"])

    def test_legacy_full_rows_with_zero_center_match_stanford_direct_reader(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "legacy.h5"
            expected = write_raw_fixture(path, native_3d=False)
            with h5py.File(path, "r+") as handle:
                records = handle["dataset/data"][:]
                records["head"]["center_sample"] = 0
                handle["dataset/data"][:] = records
            actual, support, info = load_ismrmrd(path)
            np.testing.assert_array_equal(actual, expected.transpose(0, 1, 3, 2))
            self.assertTrue(support.all())
            self.assertIn("legacy zero", info["readout_layout"])
            with self.assertRaisesRegex(ValueError, "center_sample"):
                load_ismrmrd(path, readout_layout="header")

    def test_full_row_mode_rejects_real_oversampling_and_discards(self):
        dtype = [(name, "<u2") for name in
                 ["number_of_samples", "center_sample", "discard_pre", "discard_post"]]
        heads = np.zeros(2, dtype=dtype)
        heads["number_of_samples"] = 32
        heads["center_sample"] = 16
        with self.assertRaisesRegex(ValueError, "no samples will be cropped"):
            readout_placement(heads, 16, "full-row")
        heads["number_of_samples"] = 16
        heads["discard_pre"] = 1
        with self.assertRaisesRegex(ValueError, "zero discards"):
            readout_placement(heads, 16, "full-row")

    def test_valid_partial_readout_keeps_header_placement(self):
        dtype = [(name, "<u2") for name in
                 ["number_of_samples", "center_sample", "discard_pre", "discard_post"]]
        heads = np.zeros(2, dtype=dtype)
        heads["number_of_samples"] = 8
        heads["center_sample"] = 4
        start, lo, hi, resolved, summary = readout_placement(heads, 16)
        np.testing.assert_array_equal(start, [4, 4])
        np.testing.assert_array_equal(lo, [0, 0])
        np.testing.assert_array_equal(hi, [8, 8])
        self.assertEqual(resolved, "header center_sample")

    def test_cache_sensitivities_do_not_use_unacquired_data(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            original = write_converted(root / "one.h5")
            output = prepare_one(root / "one.h5", root / "cache", slices=2, acs_lines=4)
            with h5py.File(output, "r") as handle:
                protocol = json.loads(handle.attrs["protocol_json"])
                index = protocol["selected_indices"][0]
                mask = handle["mask"][0]
                expected = acs_sensitivities(torch.from_numpy(original[index] * mask), 4)
                np.testing.assert_allclose(handle["sens"][0], expected.numpy(), rtol=1e-5, atol=1e-6)
                self.assertEqual(len(handle["source_slice"]), 2)
            sample = KneeDataset(root / "cache", ["one.h5"])[0]
            self.assertTrue(torch.all(sample["y"][~sample["mask"].expand_as(sample["y"])] == 0))

    def test_split_rejects_volume_and_subject_leakage(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ["a.h5", "b.h5", "c.h5"]:
                (root / name).touch()
            path = root / "split.json"
            document = {"train": ["a.h5"], "val": ["b.h5"], "test": ["c.h5"],
                        "subjects": {"a.h5": "same", "b.h5": "same", "c.h5": "other"}}
            path.write_text(json.dumps(document))
            with self.assertRaisesRegex(ValueError, "Subject overlap"):
                read_split(path, root)
            document["subjects"]["b.h5"] = "different"
            path.write_text(json.dumps(document))
            read_split(path, root)
            document["test"] = ["a.h5"]
            path.write_text(json.dumps(document))
            with self.assertRaisesRegex(ValueError, "Volume overlap"):
                read_split(path, root)


if __name__ == "__main__":
    unittest.main()
