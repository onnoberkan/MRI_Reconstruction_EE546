import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime import CPU_THREADS
import torch
from launch_15k import ROLES, sbatch_command, status
from reference_controls import verify_controls
from rbf_refiner import gaussian_activation


class DeadlineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(CPU_THREADS)

    def test_three_allocations_are_concurrent_a40s_and_within_debug_limit(self):
        self.assertEqual(len(ROLES),3)
        self.assertEqual(sorted(i for r in ROLES for i in r['indices']),[0,1,2])
        self.assertTrue(all(r['gpu']=='a40' and len(r['indices'])==1 for r in ROLES))
        for role in ROLES:
            command=sbatch_command(role,Path('/tmp/example.json'),0,role['wall'],'read_1763')
            self.assertIn('--gpus-per-task=a40:1',command)
            self.assertFalse(any('dependency' in c or 'array' in c for c in command))
            if role['partition']=='debug': self.assertLessEqual(role['wall'],3600)

    def test_completed_training_without_evaluations_is_not_finished(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory); job=dict(run_dir=str(p))
            (p/'training_summary.json').write_text(json.dumps(dict(completed_budget=True)))
            self.assertFalse(status(job))
            for group in ['train','val','test']:
                d=p/f'eval_{group}'; d.mkdir(); (d/'summary.json').write_text('{}')
            self.assertTrue(status(job))

    def test_longer_control_run_requires_short_window_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory); run=p/'unet'; run.mkdir()
            split=dict(train=['a'],val=['b'],test=['c'])
            sp=p/'split.json'; sp.write_text(json.dumps(split))
            shared=dict(lr=.0003,data_seed=546,loss='mse',precision='float32',batch_size=1,
                        expected_data_fingerprint='fixture')
            config=dict(kind='fastmri_unet',cascades=2,unet_width=8)
            control=dict(label='unet',seed=0,target_parameters=1_000_000,parameters=969798,
                         model_config=config,run_dir='/remote/unet')
            reference=dict(steps=2000,jobs=[control],**shared)
            rp=p/'plan.json'; rp.write_text(json.dumps(reference))
            protocol=dict(steps=2000,seed=0,split=split,data_fingerprint='fixture',**{k:v for k,v in shared.items() if k!='expected_data_fingerprint'})
            (run/'protocol.json').write_text(json.dumps(protocol))
            (run/'training_summary.json').write_text(json.dumps(dict(completed_budget=True,completed_steps=2000)))
            with (run/'history.csv').open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=['step','val_nmse']); writer.writeheader()
                writer.writerows(dict(step=s,val_nmse=v) for s,v in [(0,.9),(500,.8),(1000,.5),(1500,.6),(2000,.7)])
            for group in ['train','val','test']:
                d=run/f'eval_{group}';d.mkdir();(d/'summary.json').write_text(json.dumps(dict(checkpoint_step=1000)))
            plan=dict(steps=1500,state_domain='kspace',validate_every=500,split_file=str(sp),
                      jobs=[dict(seed=0,target_parameters=1_000_000,matched_target_parameters=969798,
                                 model_config=dict(kind='rbf',cascades=2))],**shared)
            result=verify_controls(plan,rp)
            self.assertEqual(result[0]['checkpoint_step'],1000)
            self.assertEqual(result[0]['source_training_steps'],2000)
            self.assertEqual(result[0]['comparison_window_steps'],1500)
            (run/'eval_test/summary.json').write_text(json.dumps(dict(checkpoint_step=2000)))
            with self.assertRaisesRegex(ValueError,'shorter budget'):
                verify_controls(plan,rp)

    def test_compiled_activation_graph_matches_values_and_gradients_on_cpu(self):
        # AOT-eager checks compiler graph/autograd semantics; it does not test
        # CUDA code generation or claim A40 performance.
        compiled=torch.compile(gaussian_activation,backend='aot_eager',fullgraph=True)
        x=torch.randn(1,3,5,6,dtype=torch.double,requires_grad=True)
        w=torch.randn(3,31,dtype=torch.double,requires_grad=True)
        centers=torch.linspace(-1,1,31,dtype=torch.double)
        a=compiled(x,w,centers,2/30);b=gaussian_activation(x,w,centers,2/30)
        torch.testing.assert_close(a,b)
        ga=torch.autograd.grad(a.sum(),(x,w));gb=torch.autograd.grad(b.sum(),(x,w))
        for lhs,rhs in zip(ga,gb): torch.testing.assert_close(lhs,rhs)


if __name__=='__main__': unittest.main()
