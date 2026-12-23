"""Raw data registry and restartable molecular feature cache."""
import argparse
import hashlib
import json
import os
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import AllChem, Lipinski, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'dataset'
CACHE = ROOT / '.rdkit_cache'
# Source file, SMILES field, binary task flag, label columns or exclusion rule
SOURCES = {
 'ESOL':('Regression/delaney-processed.csv','smiles',False,['measured log solubility in mols per litre']),
 'FreeSolv':('Regression/SAMPL.csv','smiles',False,['expt']),
 'Caco2':('new_data/new_regression/caco2_wang.csv','Drug',False,['Y']),
 'BBBP':('Classification/BBBP.csv','smiles',True,['p_np']),
 'BACE':('Classification/bace.csv','mol',True,['Class']),
 'ClinTox':('Classification/clintox.csv.gz','smiles',True,['FDA_APPROVED','CT_TOX']),
 'SIDER':('Classification/sider.csv.gz','smiles',True,None),
 'Lipophilicity':('Regression/Lipophilicity.csv','smiles',False,['exp']),
 'Ames':('new_data/new_classification/ames_mutagenicity.csv','Drug',True,['Y']),
 'Tox21':('Classification/tox21.csv.gz','smiles',True,None),
 'AqSolDB':('new_data/new_regression/aqsoldb.csv','Drug',False,['Y']),
 'CYP3A4':('new_data/new_classification/cyp3a4_veith.csv','Drug',True,['Y']),
 'QM8':('Regression/qm8.csv','smiles',False,None),
 'HIV':('Classification/HIV.csv','smiles',True,['HIV_active']),
 'QM9':('Regression/qm9.csv','smiles',False,None),
 'hERG':('new_data/new_classification/herg_central.csv','Drug',True,['Y'])
}
def source(name):
    path, key, binary, tasks = SOURCES[name]
    df = pd.read_csv(DATA/path, low_memory=False)
    raw = len(df)
    if (df[key] == key).any():
        half = raw//2
        if (df[key].iloc[half] != key or not
            df.iloc[:half].equals(df.iloc[half+1:].reset_index(drop=True))):
            raise ValueError(f'Unexpected embedded header in {name}')
        df = df.iloc[:half]
    cols = tasks or [c for c in df if c not in (key,'mol_id')]
    labels = df[cols].apply(pd.to_numeric,errors='raise')
    if binary and not labels.stack().dropna().isin([0,1]).all():
        raise ValueError(f'Nonbinary label in {name}')
    labels.attrs['raw_rows'] = raw
    return df[key].fillna('').tolist(),labels

def version(name):
    with (DATA/SOURCES[name][0]).open('rb') as f:
        digest = hashlib.file_digest(f,'sha256').hexdigest()
    return dict(source=digest, rdkit=rdBase.rdkitVersion,
                code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())

FP = rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=1024,includeChirality=True)
def features(s):
    mol = Chem.MolFromSmiles(s)
    if mol is None or not mol.GetNumAtoms():
        return None
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    n = mol.GetNumAtoms()
    fp = np.packbits(FP.GetFingerprintAsNumPy(mol))
    atoms = np.array([[a.GetAtomicNum(),a.GetDegree(),a.GetFormalCharge(),
                       a.GetTotalNumHs(),a.GetIsAromatic(),a.IsInRing(),
                       int(a.GetHybridization()),int(a.GetChiralTag())]
                      for a in mol.GetAtoms()],dtype=np.int16)
    bonds = np.array([(b.GetBeginAtomIdx(),b.GetEndAtomIdx(),round(2*b.GetBondTypeAsDouble()))
                      for b in mol.GetBonds()], dtype=np.int32).reshape(-1,3)
    # Cut rotatable bonds to pool chemically connected, relatively rigid groups.
    cuts = [mol.GetBondBetweenAtoms(i,j).GetIdx() for i,j in
            mol.GetSubstructMatches(Lipinski.RotatableBondSmarts)]
    parts = Chem.GetMolFrags(Chem.FragmentOnBonds(mol,cuts,addDummies=False) if cuts else mol)
    group = np.empty(n,dtype=np.int32)
    for j,part in enumerate(parts):
        group[list(part)] = j
    desc = np.array([rdMolDescriptors.CalcExactMolWt(mol), *rdMolDescriptors.CalcCrippenDescriptors(mol),
                     rdMolDescriptors.CalcTPSA(mol),rdMolDescriptors.CalcNumHBA(mol),
                     rdMolDescriptors.CalcNumHBD(mol),rdMolDescriptors.CalcNumRings(mol),
                     rdMolDescriptors.CalcNumRotatableBonds(mol),n,len(parts)],dtype=np.float32)
    status = 'ok'
    xyz = np.zeros((n,3),np.float32)
    if n > 150 or len(Chem.GetMolFrags(mol))>1 or n<2:
        status = 'large' if n>150 else 'disconnected_or_single'
    else:
        params = AllChem.EmbedParameters()
        params.randomSeed = 42
        params.maxIterations = 5
        params.optimizerForceTol = .03
        try:
            if AllChem.EmbedMolecule(mol,params) < 0:
                status = 'embedding_failed'
            else:
                xyz[:] = mol.GetConformer().GetPositions()
                if not np.isfinite(xyz).all():
                    status = 'nonfinite'
                    xyz.fill(0)
        except (RuntimeError,ValueError):
            status = 'embedding_error'
    return scaffold,fp,atoms,bonds,group,desc,status,xyz

def block(args):
    import pickle
    path, strings = args
    if not path.exists():
        tmp = path.with_suffix('.tmp')
        with tmp.open('wb') as f:
            pickle.dump([features(s) for s in strings],f,protocol=5)
        tmp.replace(path)
    return len(strings)

def prepare(names, jobs):
    RDLogger.DisableLog('rdApp.*')
    with Pool(jobs) as pool:
        for name in names:
            strings,labels = source(name)
            meta = version(name)
            folder = CACHE/name
            folder.mkdir(parents=True,exist_ok=True)
            manifest = folder/'source.json'
            if manifest.exists() and json.loads(manifest.read_text()) != meta:
                raise ValueError(f'Stale cache in {folder}. Move it before rebuilding.')
            manifest.write_text(json.dumps(meta))
            inputs = [(folder/f'{i:07}.pkl',strings[i:i+256]) for i in range(0,len(strings),256)]
            count = 0
            for j,size in enumerate(pool.imap_unordered(block,inputs)):
                count += size
                if j%32==0 or count==len(strings):
                    print(name,count,'/',len(strings),flush=True)
            (folder/'ready').write_text(str(count))

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('names',nargs='*',default=list(SOURCES))
    p.add_argument('--jobs',type=int,default=5)
    args = p.parse_args()
    prepare(args.names,args.jobs)
