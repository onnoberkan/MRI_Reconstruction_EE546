"""Verify that archived VNU-k outputs equal selection within a shorter budget."""
import csv
import json
from pathlib import Path


def verify_controls(plan, reference_path):
    reference_path=Path(reference_path)
    reference=json.loads(reference_path.read_text())
    if plan['state_domain']!='kspace' or reference['steps']<plan['steps']:
        raise ValueError('Controls require k-space state and at least the comparison update window')
    for key in ('lr','data_seed','loss','precision','batch_size','expected_data_fingerprint'):
        if reference[key]!=plan[key]: raise ValueError('Reference differs in '+key)
    results=[]
    for job in plan['jobs']:
        choices=[j for j in reference['jobs'] if (j['seed'],j['target_parameters'])==
                 (job['seed'],job['target_parameters'])]
        if len(choices)!=1: raise ValueError('Missing or ambiguous U-Net control')
        control=choices[0]; config=control['model_config']
        if (config['kind']!='fastmri_unet' or config.get('state_domain','kspace')!='kspace'
                or config['cascades']!=job['model_config']['cascades']
                or control['parameters']!=job['matched_target_parameters']):
            raise ValueError('Control architecture/state/parameter count differs')
        run=reference_path.parent/Path(control['run_dir']).name
        if not run.is_dir(): run=Path(control['run_dir'])
        protocol=json.loads((run/'protocol.json').read_text())
        training=json.loads((run/'training_summary.json').read_text())
        if (not training['completed_budget'] or training['completed_steps']<plan['steps']
                or protocol['seed']!=job['seed']):
            raise ValueError('Reference budget/seed incomplete or mismatched')
        for key in ('lr','data_seed','loss','precision','batch_size'):
            if protocol[key]!=plan[key]: raise ValueError('Control protocol differs in '+key)
        if protocol['data_fingerprint']!=plan['expected_data_fingerprint']:
            raise ValueError('Control cache fingerprint differs')
        split_path=Path(plan['split_file'])
        if split_path.exists() and protocol['split']!=json.loads(split_path.read_text()):
            raise ValueError('Control volume split differs')
        with (run/'history.csv').open() as handle:
            history=[r for r in csv.DictReader(handle) if r['val_nmse'] and int(r['step'])<=plan['steps']]
        # Include the final budget endpoint even for tiny integration fixtures.
        expected=set(range(0,plan['steps']+1,plan['validate_every']))|{plan['steps']}
        if {int(r['step']) for r in history}!=expected:
            raise ValueError('Reference lacks the complete comparison-window validation grid')
        selected=min(history,key=lambda r:float(r['val_nmse']))
        for group in ('train','val','test'):
            evaluation=json.loads((run/f'eval_{group}/summary.json').read_text())
            if evaluation['checkpoint_step']!=int(selected['step']):
                raise ValueError('Archived checkpoint is not the best within the shorter budget; export that checkpoint first')
        results.append(dict(label=control['label'],run_dir=str(run),
                            source_training_steps=training['completed_steps'],
                            comparison_window_steps=plan['steps'],checkpoint_step=int(selected['step']),
                            parameters=control['parameters']))
    return results
