import sys
from pathlib import Path
import unittest
import json
import subprocess
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime import CPU_THREADS
import torch
from torch.nn import functional as F
from rbf_refiner import RBFRefiner
from models import PilotVarNet, count_parameters
from legacy_models import PilotVarNet as LegacyVarNet
from physics import expand, reduce
from capacity_sweep import nearest_width, parameter_count


class RBFTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(CPU_THREADS)

    def test_analysis_synthesis_are_exact_adjoints(self):
        torch.manual_seed(2)
        x = torch.randn(1, 2, 7, 8, dtype=torch.double)
        w = torch.randn(3, 2, 11, 11, dtype=torch.double)
        z = torch.randn(1, 3, 7, 8, dtype=torch.double)
        self.assertAlmostEqual(float((F.conv2d(x, w, padding=5)*z).sum()),
                               float((x*F.conv_transpose2d(z, w, padding=5)).sum()), places=10)

    def test_refiner_is_gradient_of_scalar_potential(self):
        torch.manual_seed(3)
        model = RBFRefiner(3, chunk_size=2).double()
        x = torch.randn(1, 2, 7, 8, dtype=torch.double, requires_grad=True)
        gradient = torch.autograd.grad(model.potential(x), x)[0]
        torch.testing.assert_close(model(x), gradient, rtol=1e-10, atol=1e-11)

    def test_streamed_outputs_and_all_gradients_match_full_graph(self):
        torch.manual_seed(4)
        model = RBFRefiner(5, chunk_size=2).double()
        x = torch.randn(1, 2, 7, 8, dtype=torch.double, requires_grad=True)
        upstream = torch.randn_like(x)
        a, b = model(x), model.reference_forward(x)
        torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-11)
        ga = torch.autograd.grad(a, (x, model.kernels, model.coefficients), upstream)
        gb = torch.autograd.grad(b, (x, model.kernels, model.coefficients), upstream)
        for xg, yg in zip(ga, gb):
            torch.testing.assert_close(xg, yg, rtol=1e-9, atol=1e-10)
        # Ensure coefficients and both tied-kernel paths receive useful gradients.
        self.assertTrue(all(torch.isfinite(g).all() and g.abs().sum()>0 for g in ga))

    def test_streamed_input_gradient_finite_difference(self):
        model = RBFRefiner(2, chunk_size=1).double()
        x = torch.randn(1, 2, 3, 3, dtype=torch.double, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(model, (x,), eps=1e-6, atol=1e-6, rtol=1e-4))

    def test_projection_after_adam_preserves_constraints(self):
        model = RBFRefiner(4, chunk_size=3)
        with torch.no_grad():
            model.kernels.add_(3).mul_(8)
        model.project_parameters_()
        self.assertLess(float(model.kernels.detach().mean(dim=(-1,-2)).abs().max()), 2e-6)
        self.assertLessEqual(float(model.kernels.detach().flatten(1).norm(dim=1).max()), 1.000001)
        opt = torch.optim.Adam(model.parameters(), lr=.1)
        model(torch.randn(1,2,8,8)).square().mean().backward()
        opt.step(); model.project_parameters_()
        self.assertLess(float(model.kernels.detach().mean(dim=(-1,-2)).abs().max()), 2e-7)
        self.assertLessEqual(float(model.kernels.detach().flatten(1).norm(dim=1).max()), 1.000001)

    def test_reference_parameter_count_and_matched_capacity(self):
        self.assertEqual(parameter_count('rbf',48,10), 131050)
        expected = [(1_000_000,8,1776,969698), (10_000_000,26,18757,10241324),
                    (20_000_000,36,35958,19633070)]
        for budget, uw, filters, actual in expected:
            width, target = nearest_width('fastmri_unet',budget,2)
            self.assertEqual(width, uw)
            f, count = nearest_width('rbf',target,2)
            self.assertEqual((f,count),(filters,actual))
            self.assertLessEqual(abs(count-target),273)
            self.assertEqual(count,2*(273*f+1))

    def test_default_plan_pairs_actual_counts_and_freezes_sources(self):
        from capacity_sweep import ROOT, load_plan
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'plan.json'
            result = subprocess.run([sys.executable,str(ROOT/'capacity_sweep.py'),'plan','--output',str(path)],
                                    capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            plan = load_plan(path,verify_sources=True)
            self.assertEqual(plan['state_domain'],'image')
            self.assertEqual(plan['steps'],15000)
            self.assertFalse(plan['preflight'])
            self.assertTrue(plan['cache_data'])
            self.assertEqual(len(plan['jobs']),6)
            for a,b in zip(plan['jobs'][::2],plan['jobs'][1::2]):
                self.assertEqual(a['model_config']['kind'],'rbf')
                self.assertEqual(b['model_config']['kind'],'fastmri_unet')
                self.assertEqual(a['matched_target_parameters'],b['parameters'])
                self.assertLessEqual(abs(a['parameters']-b['parameters']),273)
            plan['source_sha256']['rbf_refiner.py']='changed'
            path.write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError,'Code differs'):
                load_plan(path,verify_sources=True)

    def test_kspace_unet_exactly_matches_existing_model_and_weights(self):
        torch.manual_seed(546); old = LegacyVarNet('fastmri_unet',unet_width=2)
        torch.manual_seed(546); new = PilotVarNet('fastmri_unet',unet_width=2,state_domain='kspace')
        self.assertEqual(list(old.state_dict()),list(new.state_dict()))
        for k,v in old.state_dict().items():
            self.assertTrue(torch.equal(v,new.state_dict()[k]))
        y = torch.randn(1,2,32,32,dtype=torch.complex64)
        sens = torch.ones_like(y)/2**.5
        mask = torch.zeros(1,1,32,32,dtype=torch.bool); mask[...,::4]=True
        torch.testing.assert_close(new(y*mask,mask,sens),old(y*mask,mask,sens),rtol=0,atol=0)

    def test_image_update_and_both_domains_have_finite_gradients(self):
        y = torch.randn(1,2,32,32,dtype=torch.complex64)
        yy,xx = torch.meshgrid(torch.linspace(-1,1,32),torch.linspace(-1,1,32),indexing='ij')
        sens = torch.stack([(1+.2*xx)*torch.exp(.3j*yy), (1-.3*yy)*torch.exp(-.7j*xx)])[None]
        sens = sens / sens.abs().square().sum(dim=1,keepdim=True).sqrt()
        mask = torch.zeros(1,1,32,32,dtype=torch.bool); mask[...,::4]=True
        y = y*mask
        for kind in ['rbf','fastmri_unet']:
            for domain in ['image','kspace']:
                model = PilotVarNet(kind,unet_width=2,rbf_filters=4,filter_chunk=3,state_domain=domain)
                output = model(y,mask,sens)
                output.square().mean().backward()
                self.assertTrue(torch.isfinite(output).all())
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
                restored = PilotVarNet(**model.config); restored.load_state_dict(model.state_dict())
                torch.testing.assert_close(restored(y,mask,sens),output.detach())
                if domain == 'image':
                    x = reduce(y,sens); stage = model.cascades[0]
                    ch = torch.view_as_real(x).permute(0,3,1,2).contiguous()
                    d = stage.refiner(ch).permute(0,2,3,1).contiguous()
                    gradient = reduce(mask*(expand(x,sens)-y),sens)
                    self.assertGreater(float(gradient.abs().norm()),1e-5)
                    expected = x-2*stage.dc_logit.sigmoid()*gradient-torch.view_as_complex(d)
                    torch.testing.assert_close(stage(x,y,mask,sens),expected)


if __name__ == '__main__':
    unittest.main()
