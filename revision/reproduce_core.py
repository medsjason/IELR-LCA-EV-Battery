"""Reproduce the physical-group holdout IELR/CP-IELR analysis from the v1 dataset.
This is a reconstruction of the numerical core, not the original deployed artifact.
"""
import argparse, hashlib, io, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score

SHA = '1f930269c94d6ff542d097053f9dbe9e1fab7af138a1fe7b62e1a775e31780c3'

def features(x):
    return np.column_stack((x, x[:,3]*x[:,11], x[:,3]*x[:,12], x[:,0]*x[:,10], x[:,1]*x[:,10]))

def close(y):
    b = y.copy().reshape(-1,18,12)
    b[:,:,0] = b[:,:,1:].sum(axis=2)
    return b.reshape(-1,216)

def fit(F, y, tr):
    sx, sy = StandardScaler().fit(F[tr]), StandardScaler().fit(y[tr])
    model = LinearRegression().fit(sx.transform(F[tr]), sy.transform(y[tr]))
    def predict(a): return sy.inverse_transform(model.predict(sx.transform(a)))
    return predict, sy.scale_, sx, sy, model

def metrics(y, p, sd):
    return dict(mean_R2=float(r2_score(y,p,multioutput='raw_values').mean()),
                mean_NRMSE=float(np.sqrt(np.mean(((p-y)/sd)**2,axis=0)).mean()),
                mean_NMAE=float(np.mean(np.abs((p-y)/sd))))

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('dataset',help='Original Zenodo ZIP or original CSV')
    ap.add_argument('--export',action='append',default=[],help='Optional CP-IELR browser CSV to verify; repeat for multiple files')
    ap.add_argument('--out',default='core_results')
    a=ap.parse_args(); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    path=Path(a.dataset)
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z: raw=z.read('data/final_lca_ml_dataset.csv')
    else: raw=path.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==SHA,'Dataset SHA-256 differs'
    d=pd.read_csv(io.BytesIO(raw),float_precision='round_trip'); assert d.shape==(1000,230)
    inp=d.iloc[:,1:14]; names=d.columns[14:].tolist(); x=inp.to_numpy(); y=d.iloc[:,14:].to_numpy(); F=features(x)
    physical=inp.drop(columns='Burdened'); groups=physical.groupby(list(physical),sort=False).ngroup().to_numpy()
    tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(x,groups=groups))
    assert (len(tr),len(te))==(796,204) and not set(groups[tr])&set(groups[te])
    predict,sd,sx,sy,m=fit(F,y,tr); p=predict(F[te]); cp=close(p)
    summary={'dataset_sha256':SHA,'train_rows':len(tr),'test_rows':len(te),'train_groups':len(set(groups[tr])),'test_groups':len(set(groups[te])),
             'IELR':metrics(y[te],p,sd),'CP-IELR':metrics(y[te],cp,sd)}
    c=y.reshape(-1,18,12); c=c[:,:,0]-c[:,:,1:].sum(2)
    pc=p.reshape(-1,18,12); pc=pc[:,:,0]-pc[:,:,1:].sum(2)
    X=np.c_[np.ones(len(tr)),sx.transform(F[tr])]; Xt=np.c_[np.ones(len(te)),sx.transform(F[te])]
    summary['rank_with_intercept']=int(np.linalg.matrix_rank(X))
    summary['closure_projection_max_error_SD']=float(np.max(np.abs(Xt@np.linalg.pinv(X)@c[tr]-pc)/sd[::12]))
    summary['IELR_max_closure_SD']=float(np.max(np.abs(pc)/sd[::12]))
    summary['CP_IELR_max_closure']=float(np.max(np.abs(cp[:,::12]-cp.reshape(-1,18,12)[:,:,1:].sum(2))))
    pd.DataFrame({'scenario_id':d.iloc[:,0],'physical_group':groups,'partition':np.where(np.isin(np.arange(len(d)),tr),'development','test')}).to_csv(out/'partitions.csv',index=False)
    rows=[]
    for mask in range(16):
        cols=list(range(13))+[13+i for i in range(4) if mask>>i&1]; f=F[:,cols]; fn,s,*_=fit(f,y,tr)
        rows.append(dict(mask=mask,interactions=','.join(str(i) for i in range(4) if mask>>i&1),**metrics(y[te],fn(f[te]),s)))
    pd.DataFrame(rows).to_csv(out/'ablation.csv',index=False)
    rows=[]
    for fold,(t,v) in enumerate(GroupKFold(5).split(F[tr],groups=groups[tr]),1):
        t,v=tr[t],tr[v]; fn,s,*_=fit(F,y,t); q=fn(F[v]); rows.append(dict(fold=fold,**metrics(y[v],q,s)))
    pd.DataFrame(rows).to_csv(out/'development_cv.csv',index=False)
    np.savez_compressed(out/'heldout_predictions.npz',scenario_ids=d.iloc[te,0].to_numpy(),output_names=np.array(names),actual=y[te],IELR=p,CP_IELR=cp)
    coef=m.coef_*sy.scale_[:,None]/sx.scale_[None,:]; intercept=m.intercept_*sy.scale_+sy.mean_-coef@sx.mean_
    manifest=dict(dataset_sha256=SHA,input_names=inp.columns.tolist(),output_names=names,coefficients=coef.tolist(),intercept=intercept.tolist(),note='Reconstructed coefficients, not original deployment bytes')
    (out/'reconstructed_coefficients.json').write_text(json.dumps(manifest,indent=2))
    summary['export_checks']=[]
    for file in a.export:
        e=pd.read_csv(file,float_precision='round_trip')
        for label,v in e.groupby('scenario'):
            v=v.sort_values('output_index'); assert v.output_label.tolist()==names and v.output_index.tolist()==list(range(216))
            assert (v.dataset_sha256==SHA).all()
            values=v[inp.columns.tolist()]; assert (values==values.iloc[0]).all().all()
            q=close(predict(features(values.iloc[:1].to_numpy())))[0]
            err=float(np.max(np.abs(q-v.value.to_numpy())/sd)); assert err<=1e-10,err
            summary['export_checks'].append(dict(file=Path(file).name,scenario=str(label),outputs=len(v),max_error_SD=err))
    (out/'summary.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2))

if __name__=='__main__': main()
