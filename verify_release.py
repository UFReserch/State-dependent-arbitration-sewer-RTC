"""Read-only check of the minimal public archive; reports must be saved externally."""
from pathlib import Path
import argparse,ast,csv,hashlib,json,re

ROOT=Path(__file__).resolve().parent

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4194304),b''):h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--private-id-list',type=Path)
    p.add_argument('--reference-core',type=Path);p.add_argument('--report',type=Path);a=p.parse_args()
    for private in [a.private_id_list,a.reference_core,a.report]:
        if private and private.resolve().is_relative_to(ROOT):
            raise ValueError('Private references and audit reports must remain outside this release')
    checks=[]
    def ck(name,value):checks.append(dict(check=name,passed=bool(value)))
    files=[p for p in ROOT.rglob('*') if p.is_file()]
    ck('Source/data/documentation extensions only',all(p.suffix.lower() in {'.py','.csv','.json','.md','.txt'} for p in files))
    ck('No links or caches',not any(p.is_symlink() or p.name=='__pycache__' for p in ROOT.rglob('*')))
    ck('Fig1 and Fig2 omitted',not (ROOT/'Figures/Fig1').exists() and not (ROOT/'Figures/Fig2').exists())
    ck('No spatial plotting helpers',not (ROOT/'Figures/private_panels.py').exists() and not any(ROOT.rglob('restricted_source_plot.py')))
    ck('No local hydraulic data',not (ROOT/'Figures/FigS2/data').exists())
    ck('No duplicate Diagnostic12 companion',not any(ROOT.rglob('*Diagnostic12*')))
    ck('No network/private-asset folders',not any((ROOT/d).exists() for d in ['inputs','assets','models','network','weights']))
    forbidden={'x','y','longitude','latitude','node_id','link_id','actuator_id','upstream','downstream',
        'head_m','depth_m','inflow_m3s','outflow_m3s','volume_m3s','capacity_m3','storage_capacity_m3',
        'context_path','source_result','source_path','candidate_target','active_target','settings'}
    csvfiles=list(ROOT.rglob('*.csv'));columns_ok=True
    for f in csvfiles:
        with f.open(encoding='utf-8-sig',newline='') as handle:
            columns=set(next(csv.reader(handle),[]))
        columns_ok &= not bool(columns & forbidden)
    ck('No node/facility/topology/physical-network columns',columns_ok)
    private_names={'nodes.csv','links.csv','graph_schema.npz','sensor_nodes.txt','N6_TRACE.npz','LOCAL_ASSETS.json'}
    ck('No network source filenames',not any(f.name in private_names for f in files))
    syntax_ok=True
    for f in ROOT.rglob('*.py'):
        try:ast.parse(f.read_text(encoding='utf-8'))
        except SyntaxError:syntax_ok=False
    ck('Python syntax',syntax_ok)
    ck('Functional filenames without historical version suffixes',not any(
        re.search(r'(?:^|_)v[0-9]+|project[0-9]+|20[0-9]{6}',f.stem,re.I) for f in files))
    modules={f.stem for f in (ROOT/'RTC/rtc').glob('*.py')}
    resolved=True
    for file in ROOT.rglob('*.py'):
        for node in ast.walk(ast.parse(file.read_text(encoding='utf-8'))):
            if isinstance(node,ast.ImportFrom):
                name=node.module or ''
                if name.startswith('rtc.'): resolved &= name.split('.')[1] in modules
                elif node.level and file.parent==ROOT/'RTC/rtc': resolved &= name.split('.')[0] in modules
    ck('Internal module imports resolve',resolved)
    texts=[f for f in files if f.suffix in {'.py','.csv','.json','.md','.txt'}]
    ck('Excluded strategy absent',not any(re.search(r'\bno[ _-]?control\b',f.read_text(encoding='utf-8-sig'),re.I) for f in texts))
    c=json.loads((ROOT/'RTC/controller_config.json').read_text())
    ck('Only submitted proposed RTC entry',c['methods']==['proposed'])
    ck('82 supervisory permissions and H120 clock retained',c['supervisory_controls']==82 and
       c['controlled_kinds']=={'pump':57,'orifice':16,'weir':9} and c['control_seconds']==600 and
       c['observation_seconds']==300 and c['history_frames']==13 and c['label_free_horizon_minutes']==120)
    with (ROOT/'Figures/FigS1/data/action_effect_pairs.csv').open() as f:n1=sum(1 for _ in csv.DictReader(f))
    with (ROOT/'Figures/FigS1/data/candidate_return_pairs.csv').open() as f:n2=sum(1 for _ in csv.DictReader(f))
    ck('Only required prediction pair populations',n1==40 and n2==90)
    with (ROOT/'Figures/Fig6/data/system_flood_balance.csv').open() as f:balance=list(csv.DictReader(f))
    ck('Fig6 public data are three system totals only',len(balance)==3 and
        abs(float(balance[0]['volume_m3'])+float(balance[1]['volume_m3'])-float(balance[2]['volume_m3']))<1e-6)
    if a.reference_core:
        from collections import Counter
        class Computation(ast.NodeTransformer):
            def visit_Import(self,node): return None
            def visit_ImportFrom(self,node): return None
            def visit_Expr(self,node):
                if isinstance(node.value,ast.Constant) and isinstance(node.value.value,str): return None
                return self.generic_visit(node)
        def definitions(folder):
            values=[]
            for file in folder.glob('*.py'):
                tree=ast.parse(file.read_text(encoding='utf-8'))
                for node in tree.body:
                    if isinstance(node,(ast.FunctionDef,ast.ClassDef,ast.Assign,ast.AnnAssign)):
                        values.append(ast.dump(Computation().visit(node),include_attributes=False))
            return Counter(values)
        released=definitions(ROOT/'RTC/rtc');reference=definitions(a.reference_core)
        ck('Core computational definitions unchanged',all(reference[k]>=n for k,n in released.items()))
    if a.private_id_list:
        ids=json.loads(a.private_id_list.read_text(encoding='utf-8'))
        pattern=re.compile(r'(?<![A-Za-z0-9_])(?:'+'|'.join(re.escape(x) for x in ids if len(x)>=3)+r')(?![A-Za-z0-9_])')
        ck('Confidential original identifier scan',not any(pattern.search(f.read_text(encoding='utf-8-sig')) for f in texts))
    sums=ROOT/'SHA256SUMS.txt'
    if sums.exists():
        expected={name:digest for digest,name in (line.split('  ',1) for line in sums.read_text().splitlines() if line)}
        actual={f.relative_to(ROOT).as_posix():sha(f) for f in files if f!=sums}
        ck('Exact release inventory and hashes',actual==expected)
    result=dict(status='PASS' if all(r['passed'] for r in checks) else 'FAIL',
        passed=sum(r['passed'] for r in checks),failed=sum(not r['passed'] for r in checks),
        files=len(files),bytes=sum(f.stat().st_size for f in files),csv_files=len(csvfiles),checks=checks)
    if a.report:
        a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))
    raise SystemExit(0 if result['status']=='PASS' else 1)

if __name__=='__main__':main()
