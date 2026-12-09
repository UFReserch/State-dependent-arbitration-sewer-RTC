"""Render public aggregate-result plots outside the source-only upload folder."""
from pathlib import Path
import argparse,os,shutil,subprocess,sys
ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    out=a.output.resolve()
    if out.is_relative_to(ROOT) or ROOT.is_relative_to(out):
        raise ValueError('Choose a separate output directory outside the public source package')
    if out.exists() and any(out.iterdir()):raise FileExistsError('Use an empty output directory')
    shutil.copytree(ROOT/'Figures',out/'Figures',dirs_exist_ok=True)
    env=os.environ.copy();env['PYTHONDONTWRITEBYTECODE']='1';env['MPLBACKEND']='Agg'
    scripts={'Fig3': 'plot_reconstruction_and_runtime.py', 'Fig4': 'plot_flood_mitigation.py', 'Fig5': 'plot_candidate_arbitration.py', 'Fig6': 'plot_system_flood_balance.py', 'Fig7': 'plot_hydraulic_utilization.py', 'FigS1': 'plot_prediction_errors.py', 'FigS2': 'plot_local_hydraulics.py'}
    for name in ['Fig3','Fig4','Fig5','Fig6','Fig7','FigS1']:
        subprocess.run([sys.executable,str(out/'Figures'/name/scripts[name])],env=env,check=True)
        print(name+' complete',flush=True)
    print('Fig. S2 is source-only: private local hydraulic data are not distributed.')
if __name__=='__main__':main()
