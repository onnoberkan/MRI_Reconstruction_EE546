"""Generated CPU fixtures: no preflight; test resume, scoring and control reuse."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from runtime import CPU_THREADS
import h5py
import numpy as np
import torch
from data import KneeDataset
from physics import fftnc_np, line_mask


def fixtures(folder):
    cache = folder/'cache'; cache.mkdir()
    yy,xx = np.mgrid[-1:1:32j,-1:1:32j]
    sens = np.stack([np.exp(.2j*xx),np.exp(-.3j*yy)]).astype(np.complex64)/np.sqrt(2)
    names=[]
    for i in range(4):
        name=f'subject_{i}.h5'; names.append(name)
        image=np.stack([np.exp(-5*((xx-.03*i)**2+(yy+.02*j)**2)) for j in range(2)]).astype(np.float32)
        coil=image[:,None]*sens[None]
        k=fftnc_np(coil,(-2,-1))
        masks=np.stack([np.broadcast_to(line_mask(32,4,4,100*i+j),(32,32)) for j in range(2)])
        protocol=dict(schema=1,acceleration=4.,acs_lines=4,mask_seed=0,
                      sensitivity='synthetic unit-norm maps',scaling='synthetic fixture',
                      mask_protocol='fixed fixture masks',readout_layout_requested='synthetic',volume=name)
        with h5py.File(cache/name,'w') as f:
            f['kspace']=k; f['mask']=masks
            f['sens']=np.broadcast_to(sens,(2,*sens.shape)).copy()
            f['target']=np.sqrt((np.abs(coil)**2).sum(axis=1)).astype(np.float32)
            f['scale']=np.ones(2,dtype=np.float32); f['source_slice']=np.array([0,1])
            f.attrs['protocol_json']=json.dumps(protocol)
    split=dict(train=names[:2],val=names[2:3],test=names[3:],subjects={n:Path(n).stem for n in names})
    path=folder/'split.json'; path.write_text(json.dumps(split))
    return cache,path,KneeDataset(cache,names).fingerprint()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state-domain',choices=['image','kspace'],default='image')
    args=parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='vn-rbf-integration-') as directory:
        folder=Path(directory); cache,split,fingerprint=fixtures(folder)
        env=dict(os.environ,MPLCONFIGDIR=os.environ.get('MPLCONFIGDIR','/private/tmp/ee546-mpl'))
        def run(*command,okay=True):
            result=subprocess.run([sys.executable,*map(str,command)],cwd=ROOT,env=env)
            if okay and result.returncode: raise RuntimeError(f'Command failed: {command}')
            if not okay: assert result.returncode != 0
        plan=folder/'study/plan.json'
        run('capacity_sweep.py','plan','--state-domain',args.state_domain,'--budgets',.02,.06,
            '--steps',3,'--max-hours',.000001,'--data-dir',cache,'--split-file',split,
            '--data-fingerprint',fingerprint,'--filter-chunk',8,'--output',plan)
        document=json.loads(plan.read_text()); before=plan.read_bytes()
        run('capacity_sweep.py','plan','--output',plan,okay=False)
        assert before==plan.read_bytes()
        assert len(document['jobs'])==4
        for job in document['jobs']:
            command=['capacity_sweep.py','run','--plan',plan,'--index',job['index'],
                     '--device','cpu','--workers',0]
            run(*command)
            path=Path(job['run_dir'])
            assert not json.loads((path/'training_summary.json').read_text())['completed_budget']
            assert not (path/'eval_test').exists()
            for _ in range(2): run(*command,'--resume')
            t=json.loads((path/'training_summary.json').read_text())
            assert t['completed_budget'] and t['completed_steps']==3
            summaries=[json.loads((path/f'eval_{s}/summary.json').read_text()) for s in ['train','val','test']]
            assert len({r['checkpoint_step'] for r in summaries})==1
            assert all(r['model_config']==job['model_config'] for r in summaries)
            checkpoint=torch.load(path/'last.pt',map_location='cpu',weights_only=False)
            if job['model_config']['kind']=='rbf':
                for key,value in checkpoint['model'].items():
                    if key.endswith('kernels'):
                        assert float(value.mean(dim=(-1,-2)).abs().max())<1e-6
                        assert float(value.flatten(1).norm(dim=1).max())<=1.000001
            old=(path/'eval_test/summary.json').read_bytes()
            run(*command,'--resume')
            assert old==(path/'eval_test/summary.json').read_bytes()
        run('capacity_sweep.py','summarize','--plan',plan)
        summary=json.loads((plan.parent/'comparison/summary.json').read_text())
        assert len(summary['runs'])==4 and {r['refiner'] for r in summary['runs']}=={'rbf','fastmri_unet'}
        assert {r['state_domain'] for r in summary['runs']}=={args.state_domain}
        assert (plan.parent/'comparison/capacity_curves.png').is_file()
        assert not (plan.parent/'preflight').exists()
        import csv
        with (plan.parent/'comparison/paired_differences.csv').open() as handle:
            differences=list(csv.DictReader(handle))
        assert len(differences)==8 and {r['state_domain'] for r in differences}=={args.state_domain}
        # An image-state comparison must reject archived k-space controls.
        if args.state_domain=='image':
            run('capacity_sweep.py','summarize','--plan',plan,'--reference-plan',plan,
                '--output-dir',folder/'must_not_exist',okay=False)
            assert not (folder/'must_not_exist').exists()
        else:
            # Reuse the finished fixture controls as a legacy-style k-space plan.
            rbf=dict(document); rbf['family']='rbf'
            rbf['jobs']=[j for j in document['jobs'] if j['model_config']['kind']=='rbf']
            reference=dict(document); reference['jobs']=[j for j in document['jobs'] if j['model_config']['kind']=='fastmri_unet']
            # Simulate the completed parent U-Net metadata format: k-space is
            # implicit and evaluation summaries contain kind, not full config.
            reference.pop('state_domain')
            for job in reference['jobs']:
                job['model_config']=dict(job['model_config'])
                job['model_config'].pop('state_domain')
                path=Path(job['run_dir']); pp=path/'protocol.json'
                protocol=json.loads(pp.read_text()); protocol['model_config']=job['model_config']
                pp.write_text(json.dumps(protocol))
                for group in ['train','val','test']:
                    ep=path/f'eval_{group}/summary.json'
                    evaluation=json.loads(ep.read_text()); evaluation.pop('model_config')
                    ep.write_text(json.dumps(evaluation))
            rp=folder/'rbf_plan.json'; up=folder/'unet_plan.json'
            rp.write_text(json.dumps(rbf)); up.write_text(json.dumps(reference))
            run('capacity_sweep.py','summarize','--plan',rp,'--reference-plan',up,
                '--output-dir',folder/'bridge_comparison')
            assert len(json.loads((folder/'bridge_comparison/summary.json').read_text())['runs'])==4
        print(f'RBF INTEGRATION PASS ({args.state_domain})')


if __name__=='__main__':
    main()
