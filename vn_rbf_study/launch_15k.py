"""Plan/submit three k-space RBF runs, each with 15k updates on one A40.

Default is plan only. --submit reserves the three listed A40s. Existing VNU-k
controls are verified against a common 15k selection window. Debug jobs may submit one
continuation within the common two-hour deadline. No preflight jobs run.
"""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
ROLES = [
    dict(name='rbf20_a40', indices=[2], partition='gpu', node='a04-06', gpu='a40', cpus=4, memory='32G', wall=7200),
    dict(name='rbf10_a40', indices=[1], partition='debug', node='b11-09', gpu='a40', cpus=4, memory='32G', wall=3540),
    dict(name='rbf1_a40', indices=[0], partition='debug', node='b11-09', gpu='a40', cpus=4, memory='32G', wall=3540),
]


def seconds_text(seconds):
    return f'{seconds//3600:02d}:{seconds%3600//60:02d}:{seconds%60:02d}'


def status(job):
    path = Path(job['run_dir'])/'training_summary.json'
    return (path.exists() and json.loads(path.read_text()).get('completed_budget', False)
            and all((path.parent/f'eval_{s}/summary.json').exists() for s in ('train','val','test')))


def sbatch_command(role, launch_path, segment, seconds, account):
    return ['sbatch', '--parsable', f'--account={account}', f'--partition={role["partition"]}',
            f'--nodelist={role["node"]}', '--nodes=1', '--ntasks=1',
            f'--gpus-per-task={role["gpu"]}:1', f'--cpus-per-task={role["cpus"]}',
            f'--mem={role["memory"]}', f'--time={seconds_text(seconds)}', '--signal=USR1@300',
            f'--job-name=vn15k-{role["name"]}',
            f'--output={ROOT}/logs/15k-{role["name"]}-%j.out', '--export=ALL',
            str(ROOT/'slurm/group.sbatch'), str(launch_path), role['name'], str(segment), str(seconds)]


def append_event(path, event):
    with path.open('a') as handle:
        handle.write(json.dumps(dict(time=time.time(), **event))+'\n')


def execute_role(launch_path, role_name, segment, wall):
    launch = json.loads(launch_path.read_text())
    role = next(r for r in launch['roles'] if r['name'] == role_name)
    plan = json.loads(Path(launch['plan']).read_text())
    jobs = [plan['jobs'][i] for i in role['indices']]
    active = [j for j in jobs if not status(j)]
    if not active:
        return
    remaining = math.floor(launch['deadline_epoch']-time.time())
    if remaining < 1200:
        print('INCOMPLETE: insufficient time remains before the submission deadline',flush=True)
        return
    wall = min(wall, remaining)
    # Reserve time inside each allocation for final checkpoint/evaluation.
    # Short partitions are sliced; the scientific budget remains 15,000.
    segment_hours = max(.02, (wall-900)/3600)
    env = dict(os.environ, VN_GPU_MEMORY_FRACTION='.45' if len(jobs)>1 else '1',
               VN_COMPILE_RBF='1' if launch['compile_rbf'] else '0',
               TORCHINDUCTOR_CACHE_DIR=str(ROOT/'compiler_cache'), TRITON_CACHE_DIR=str(ROOT/'triton_cache'))
    children = []
    cancelled = [False]
    def forward(signum, frame):
        if signum in (signal.SIGINT, signal.SIGTERM): cancelled[0] = True
        for _, process in children:
            if process.poll() is None:
                try: os.killpg(process.pid,signum)
                except ProcessLookupError: pass
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGUSR1):
        signal.signal(sig, forward)
    for job in active:
        command = [launch['python'], str(ROOT/'capacity_sweep.py'), 'run', '--plan', launch['plan'],
                   '--index', str(job['index']), '--device', 'cuda', '--workers', '0',
                   '--segment-hours', str(segment_hours)]
        if (Path(job['run_dir'])/'last.pt').exists():
            command += ['--resume']
        print('Starting',job['label'], 'on',role['node'],flush=True)
        children.append((job,subprocess.Popen(command,cwd=ROOT,env=env,start_new_session=True)))
    deadline = min(time.time()+wall, launch['deadline_epoch'])
    warned, terminated = False, False
    while any(process.poll() is None for _,process in children):
        now = time.time()
        if now >= deadline-300 and not warned:
            forward(signal.SIGUSR1,None); warned=True
        if now >= deadline and not terminated:
            for _,process in children:
                if process.poll() is None:
                    try: os.killpg(process.pid,signal.SIGTERM)
                    except ProcessLookupError: pass
            terminated=True
        if now >= deadline+10:
            for _,process in children:
                if process.poll() is None:
                    try: os.killpg(process.pid,signal.SIGKILL)
                    except ProcessLookupError: pass
        time.sleep(1)
    codes = [(job['label'],process.returncode) for job,process in children]
    append_event(launch_path.parent/'execution.jsonl',dict(role=role_name,segment=segment,exit_codes=codes))
    if any(code for _,code in codes) and not terminated:
        raise RuntimeError(f'Training/evaluation failed: {codes}; completed outputs retained')
    incomplete = [j for j in jobs if not status(j)]
    if not incomplete:
        print('Role completed all 15k budgets:',role_name,flush=True)
        return
    remaining = math.floor(launch['deadline_epoch']-time.time())
    if not cancelled[0] and role['partition']=='debug' and segment==0 and remaining>=1200:
        duration = min(role['wall'],remaining)
        command = sbatch_command(role,launch_path,1,duration,launch['account'])
        result = subprocess.run(command,capture_output=True,text=True,check=True)
        job_id = result.stdout.strip().split(';')[0]
        append_event(launch_path.parent/'execution.jsonl',dict(role=role_name,continuation_job=job_id,
                                                              remaining_seconds=remaining))
        print('Submitted continuation',job_id,'for',role_name,flush=True)
    else:
        print('INCOMPLETE: saved progress; deadline/segment limit reached:',role_name,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--submit',action='store_true')
    parser.add_argument('--plan',type=Path,default=ROOT/'runs/stanford_rbf_kspace_15k_seed0/plan.json')
    parser.add_argument('--reference-plan',type=Path,default=Path('/scratch1/berkan/stanford_knee_pilot/runs/capacity_fastmri_seed0/plan.json'))
    parser.add_argument('--account',default=os.environ.get('CARC_ACCOUNT','read_1763'))
    parser.add_argument('--no-compile-rbf',action='store_true')
    parser.add_argument('--execute',nargs=4,metavar=('LAUNCH','ROLE','SEGMENT','WALL'))
    args = parser.parse_args()
    if args.execute:
        path,role,segment,wall=args.execute
        execute_role(Path(path),role,int(segment),int(wall)); return
    python = os.environ.get('PILOT_PYTHON',str(ROOT/'.venv/bin/python'))
    plan_path=args.plan.resolve()
    if not plan_path.exists():
        command = [python,str(ROOT/'capacity_sweep.py'),'plan','--family','rbf','--state-domain','kspace',
                   '--steps','15000','--max-hours','1.65','--filter-chunk','64',
                   '--data-dir',os.environ.get('PILOT_DATA','/scratch1/berkan/stanford_knee_pilot/data/cache'),
                   '--split-file',os.environ.get('CAPACITY_SPLIT','/scratch1/berkan/stanford_knee_pilot/data/split_19vol_seed546.json'),
                   '--output',str(plan_path)]
        if args.no_compile_rbf: command+=['--no-compile-rbf']
        subprocess.run(command,check=True,cwd=ROOT)
    from capacity_sweep import load_plan
    plan=load_plan(plan_path,verify_sources=True)
    expected=[('rbf',1000000),('rbf',10000000),('rbf',20000000)]
    if (plan['steps']!=15000 or plan['state_domain']!='kspace' or plan.get('preflight') is not False
            or [(j['model_config']['kind'],j['target_parameters']) for j in plan['jobs']]!=expected):
        raise ValueError('Launcher requires the fresh three-run, k-space RBF 15k plan, without preflight')
    if plan.get('compile_rbf',True)==args.no_compile_rbf:
        raise ValueError('Compiler option differs from existing frozen plan')
    from reference_controls import verify_controls
    controls=verify_controls(plan,args.reference_plan)
    launch_path=plan_path.parent/'submission.json'
    if launch_path.exists():
        raise FileExistsError('Submission already recorded; inspect execution.jsonl before any resubmission')
    (ROOT/'logs').mkdir(exist_ok=True)
    now=time.time()
    launch=dict(plan=str(plan_path),python=python,roles=ROLES,account=args.account,
                reference_plan=str(args.reference_plan.resolve()),reference_controls=controls,
                compile_rbf=plan['compile_rbf'],deadline_epoch=now+7200,
                note='Three concurrent A40 allocations; existing VNU-k controls selected by 15k. Deadline is a target, not a runtime guarantee.')
    for role in ROLES:
        print(' '.join(sbatch_command(role,launch_path,0,role['wall'],args.account)),flush=True)
    if not args.submit:
        print('Plan only. Re-run this command with --submit to launch all three A40 allocations.'); return
    with launch_path.open('x') as handle: json.dump(launch,handle,indent=2)
    for role in ROLES:
        result=subprocess.run(sbatch_command(role,launch_path,0,role['wall'],args.account),
                              capture_output=True,text=True)
        append_event(plan_path.parent/'execution.jsonl',dict(role=role['name'],
                    submission_returncode=result.returncode,stdout=result.stdout.strip(),stderr=result.stderr.strip()))
        if result.returncode:
            raise RuntimeError('Submission failed; previous allocations may be running. See execution.jsonl.')
        print('Submitted',role['name'],result.stdout.strip(),flush=True)


if __name__=='__main__':
    main()
