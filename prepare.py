"""Reuse existing locally downloaded PlantDoc manifest; avoid downloading twice."""
import subprocess,sys
from pathlib import Path
from core import ROOT
def main():
    own=ROOT/'manifest.csv'
    if own.is_file(): return own
    prior=Path.home()/'Downloads'/'LeafVision_11C_AutoData'/'LeafVision_11C_AutoData'/'manifest.csv'
    if prior.is_file():
        print('Reusing existing dataset:',prior)
        return prior
    print('Paste full path to existing manifest.csv (Enter to download fresh):')
    v=input().strip().strip('"')
    if v:
        p=Path(v)
        if not p.is_file():raise FileNotFoundError(p)
        return p.resolve()
    subprocess.run([sys.executable,str(ROOT/'download_plantdoc.py')],cwd=ROOT,check=True)
    return own
if __name__=='__main__':
    p=main()
    subprocess.run([sys.executable,str(ROOT/'train.py'),'--manifest',str(p)],cwd=ROOT,check=True)
