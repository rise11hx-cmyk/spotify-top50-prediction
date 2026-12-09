"""Run the offline Part3 pipeline; Part2 inputs are read-only."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]

def main():
    parser=argparse.ArgumentParser(description='复现Part3聚类、画像、预测对比、核验、图片与报告。')
    parser.add_argument('--reuse-clusters',action='store_true',help='使用随包冻结中心，跳过开发期重新拟合。')
    args=parser.parse_args()
    steps=[] if args.reuse_clusters else ['run_clustering.py']
    steps+=['run_alignment.py','run_profiles_and_paths.py','validate_results.py','make_figures.py','build_report.py']
    env=os.environ.copy()
    env.update({'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})
    for step in steps:
        print('\n执行：',step,flush=True)
        subprocess.run([sys.executable,str(ROOT/'code'/step)],cwd=ROOT,env=env,check=True)
    # Exclude the manifest itself, temporary notebook checkpoints and bytecode.
    entries={}
    for path in sorted(ROOT.rglob('*')):
        if not path.is_file() or path.name=='manifest.json' or '__pycache__' in path.parts or '.ipynb_checkpoints' in path.parts:continue
        entries[str(path.relative_to(ROOT))]={'bytes':path.stat().st_size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    (ROOT/'manifest.json').write_text(json.dumps({'version':'Part3-v1.1','files':entries},ensure_ascii=False,indent=2)+'\n')
    print('\n完成。主代码为根目录中文注释Notebook；报告在report，图形在figures。')

if __name__=='__main__':main()
