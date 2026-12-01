"""Train and evaluate five multi-output LCA surrogate models.

The evaluation uses random and group-disjoint partitions, training-only
standardisation and per-output metrics. Checkpoints are validated against
the dataset, model configuration and partition indices before reuse.
"""
from pathlib import Path
import hashlib
import json
import os
import platform
import time
import joblib
from joblib import parallel_backend
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import train_test_split,GroupShuffleSplit,GroupKFold,KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
import xgboost
from xgboost import XGBRegressor
import torch
from torch.utils.data import TensorDataset,DataLoader
from model_runtime import INPUTS,FEATURES,features,make_mlp,predict

ROOT=Path(__file__).resolve().parent
DATASET=ROOT/'data/final_lca_ml_dataset.csv'
OUT=ROOT/'outputs/experiment'
KINDS=['LR','IELR','RF','MLP','XGB']
NAMES={'LR':'Original LR','IELR':'Enhanced LR (IELR)','RF':'Random Forest','MLP':'MLP','XGB':'XGBoost'}
CONFIG={'seed':42,'normalization_ddof':0,'rf_trees':300,
        'xgb':dict(n_estimators=300,learning_rate=.05,max_depth=4,subsample=.9,colsample_bytree=.9,
                   objective='reg:squarederror',random_state=42,n_jobs=1),
        'mlp':{'hidden':[128,256,128],'dropout':[.1,.1,0],'epochs':500,'batch_size':32,'learning_rate':.001,
               'optimizer':'Adam','loss':'MSE','device':'CPU','threads':2}}


def metrics(ytrain,true,pred,columns):
    sd=np.std(ytrain,axis=0,ddof=0)
    assert np.all(sd>0)
    err=true-pred
    r2=r2_score(true,pred,multioutput='raw_values')
    np.testing.assert_allclose(r2,1-(err**2).sum(axis=0)/((true-true.mean(axis=0))**2).sum(axis=0),atol=1e-12,rtol=1e-10)
    result=pd.DataFrame({'Output':columns,'R2':r2,'RMSE':np.sqrt((err**2).mean(axis=0)),
                         'MAE':np.abs(err).mean(axis=0),'Training SD (ddof=0)':sd})
    result['NRMSE']=result.RMSE/sd;result['NMAE']=result.MAE/sd
    assert np.isfinite(result.iloc[:,1:].to_numpy()).all()
    return result


def summary(kind,detail,tr,te,groups,split,seconds):
    return {'Model':NAMES[kind],'Kind':kind,'Split':split,'Mean R2':detail.R2.mean(),
            'Median R2':detail.R2.median(),'Minimum R2':detail.R2.min(),
            'Mean NRMSE':detail.NRMSE.mean(),'Mean NMAE':detail.NMAE.mean(),
            'Train scenarios':len(tr),'Test scenarios':len(te),'Train groups':len(np.unique(groups[tr])),
            'Test groups':len(np.unique(groups[te])),'Shared groups':len(np.intersect1d(groups[tr],groups[te])),
            'Fit seconds':seconds}


def fit(kind,raw,y,outputs,tr,te,split,sha,config_sha):
    dest=OUT/'models'/split
    dest.mkdir(parents=True,exist_ok=True)
    path=dest/f'{kind}.joblib'
    if path.exists():
        bundle=joblib.load(path)
        assert bundle['dataset_sha256']==sha and bundle['config_sha256']==config_sha
        np.testing.assert_array_equal(bundle['train_indices'],tr)
        np.testing.assert_array_equal(bundle['test_indices'],te)
        print('Reusing verified checkpoint',split,kind,flush=True)
        return bundle,predict(bundle,raw[te])
    torch.manual_seed(42);np.random.seed(42)
    xs,ys=StandardScaler(),StandardScaler()
    x=features(raw,kind=='IELR')
    xt,yt=xs.fit_transform(x[tr]),ys.fit_transform(y[tr])
    xv=xs.transform(x[te])
    assert int(xs.n_samples_seen_)==len(tr)==int(ys.n_samples_seen_)
    start=time.perf_counter();history=None;state=None
    if kind in ['LR','IELR']:model=LinearRegression().fit(xt,yt)
    elif kind=='RF':model=RandomForestRegressor(n_estimators=300,random_state=42,n_jobs=-1).fit(xt,yt)
    elif kind=='XGB':
        model=MultiOutputRegressor(XGBRegressor(**CONFIG['xgb']),n_jobs=min(8,os.cpu_count() or 1))
        with parallel_backend('threading'):model.fit(xt,yt)
    elif kind=='MLP':
        torch.set_num_threads(2)
        net=make_mlp(xt.shape[1],len(outputs))
        loader=DataLoader(TensorDataset(torch.tensor(xt,dtype=torch.float32),torch.tensor(yt,dtype=torch.float32)),batch_size=32,shuffle=True)
        opt=torch.optim.Adam(net.parameters(),lr=.001);loss_fn=torch.nn.MSELoss();history=[]
        testx=torch.tensor(xv,dtype=torch.float32);testy=torch.tensor(ys.transform(y[te]),dtype=torch.float32)
        for epoch in range(500):
            net.train();losses=[]
            for bx,by in loader:
                opt.zero_grad();loss=loss_fn(net(bx),by);loss.backward();opt.step();losses.append(loss.item())
            net.eval()
            with torch.no_grad():val=loss_fn(net(testx),testy).item()
            history.append([epoch+1,float(np.mean(losses)),val])
            if (epoch+1)%100==0:print(split,'MLP epoch',epoch+1,'/500',flush=True)
        # Fixed 500 epochs, no early stopping or selection using test loss.
        state={k:v.detach().cpu().numpy() for k,v in net.state_dict().items()};model=None
        pd.DataFrame(history,columns=['Epoch','Training scaled MSE','Test scaled MSE (diagnostic only)']).to_csv(dest/'MLP_loss.csv',index=False)
    else:raise ValueError(kind)
    seconds=time.perf_counter()-start
    model_id=f'ielr-lca-{kind.lower()}-{split}-{sha[:10]}'
    bundle={'format_version':1,'model':model,'state_dict':state,'model_kind':kind,'model_name':NAMES[kind],
            'model_id':model_id,'uses_interactions':kind=='IELR','x_scaler':xs,'y_scaler':ys,
            'input_columns':INPUTS,'feature_columns':FEATURES if kind=='IELR' else INPUTS,'output_columns':outputs,
            'train_indices':tr,'test_indices':te,'dataset_sha256':sha,'config_sha256':config_sha,
            'split':split,'fit_seconds':seconds,'config':CONFIG}
    joblib.dump(bundle,path,compress=3)
    p=predict(bundle,raw[te])
    assert p.shape==(len(te),216)
    print('FINISHED',split,NAMES[kind],'seconds',round(seconds,2),flush=True)
    return bundle,p


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    for folder in ['metrics','predictions','models','plots','best_model']:(OUT/folder).mkdir(exist_ok=True)
    df=pd.read_csv(DATASET);outputs=[c for c in df if c not in INPUTS+['S/N']]
    assert df.shape==(1000,230) and len(outputs)==216
    raw,y=df[INPUTS].to_numpy(),df[outputs].to_numpy()
    assert np.isfinite(raw).all() and np.isfinite(y).all()
    ids=df['S/N'].to_numpy();assert np.array_equal(ids,np.arange(1,1001))
    integrity=[['Scenarios',1000],['Input columns',13],['Environmental outputs',216]]
    for metal in ['Aluminium','Copper']:
        err=df[metal+'(kg)']-df[[metal+'_'+s+'(kg)' for s in ['Recycled','Disposal','Scrap']]].sum(axis=1)
        n=int((err.abs()>1e-9).sum());assert n==0
        integrity.append([metal+' mass-balance failures (>1e-9 kg)',n])
    assert ((df.Electricity+df.Solar)==1).all()
    unique,groups=np.unique(raw,axis=0,return_inverse=True)
    integrity.extend([['Distinct complete input groups',len(unique)],['Missing/non-finite records',0],['Grid/solar conflicts',0]])
    sha=hashlib.sha256(DATASET.read_bytes()).hexdigest()
    config_sha=hashlib.sha256(json.dumps(CONFIG,sort_keys=True).encode()).hexdigest()
    (OUT/'run_configuration.json').write_text(json.dumps({'dataset':str(DATASET.relative_to(ROOT)),'dataset_sha256':sha,'configuration':CONFIG,
        'software':{'Python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,
                    'scikit-learn':sklearn.__version__,'xgboost':xgboost.__version__,'torch':torch.__version__,'joblib':joblib.__version__}},indent=2),encoding='utf-8')
    random_tr,random_te=train_test_split(np.arange(len(df)),test_size=.2,random_state=42)
    group_tr,group_te=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(raw,y,groups))
    cv_splits=list(GroupKFold(n_splits=5).split(raw,y,groups))
    all_summaries=[];all_details=[];fold_assign=np.zeros(len(df),int)
    archives={'actual':y,'scenario_ids':ids,'input_groups':groups}
    def evaluate(split,tr,te,kinds):
        if split.startswith('group'):
            assert not np.intersect1d(groups[tr],groups[te]).size
            assert not set(map(tuple,raw[tr])).intersection(map(tuple,raw[te]))
        archives[f'{split}_train']=tr;archives[f'{split}_test']=te
        for kind in kinds:
            b,p=fit(kind,raw,y,outputs,tr,te,split,sha,config_sha)
            detail=metrics(y[tr],y[te],p,outputs)
            stats=summary(kind,detail,tr,te,groups,split,b['fit_seconds'])
            all_summaries.append(stats)
            detail.insert(0,'Model',NAMES[kind]);detail.insert(0,'Split',split)
            all_details.append(detail)
            detail.to_csv(OUT/'metrics'/f'{split}_{kind}_per_output.csv',index=False)
            archives[f'{split}_{kind}']=p
            if split in ['random_80_20','group_holdout'] or split=='sensitivity_70_30':
                frame=pd.concat([pd.DataFrame({'S/N':ids[te]}),pd.DataFrame(y[te],columns=outputs),
                                 pd.DataFrame(p,columns=['predicted_'+n for n in outputs])],axis=1)
                frame.to_csv(OUT/'predictions'/f'{split}_{kind}.csv',index=False)
            print(split,kind,'Mean R2',f'{stats["Mean R2"]:.10f}','NRMSE',f'{stats["Mean NRMSE"]:.8f}',flush=True)
        pd.DataFrame(all_summaries).to_csv(OUT/'metrics'/'evaluation_progress.csv',index=False)
        np.savez_compressed(OUT/'predictions'/'all_evaluation_predictions.npz',**archives)
    evaluate('random_80_20',random_tr,random_te,KINDS)
    evaluate('group_holdout',group_tr,group_te,KINDS)
    for fold,(tr,te) in enumerate(cv_splits,1):
        fold_assign[te]=fold
        evaluate(f'group_fold_{fold}',tr,te,KINDS)
    results=pd.DataFrame(all_summaries)
    folds=results[results.Split.str.startswith('group_fold_')].copy()
    folds.insert(0,'Fold',folds.Split.str[-1].astype(int))
    ranking=[]
    for kind in KINDS:
        f=folds[folds.Kind==kind]
        ranking.append({'Model':NAMES[kind],'Kind':kind,**{c:float(f[c].mean()) for c in ['Mean R2','Mean NRMSE','Mean NMAE']},
                        **{c+' SD':float(f[c].std(ddof=1)) for c in ['Mean R2','Mean NRMSE','Mean NMAE']}})
    ranking=pd.DataFrame(ranking).sort_values(['Mean R2','Mean NRMSE','Mean NMAE'],ascending=[False,True,True]).reset_index(drop=True)
    ranking.insert(0,'Rank',np.arange(1,6))
    best=ranking.Kind.iloc[0]
    print('SELECTED BEST MODEL:',NAMES[best],flush=True)
    # Shuffled five-fold sensitivity analysis for the selected model.
    for fold,(tr,te) in enumerate(KFold(n_splits=5,shuffle=True,random_state=42).split(raw),1):
        evaluate(f'random_fold_{fold}',tr,te,[best])
    tr70,te70=train_test_split(np.arange(len(df)),test_size=.3,random_state=42)
    evaluate('sensitivity_70_30',tr70,te70,[best])
    results=pd.DataFrame(all_summaries)
    details=pd.concat(all_details,ignore_index=True)
    ranking.to_csv(OUT/'metrics'/'Group_CV_Model_Ranking.csv',index=False)
    results.to_csv(OUT/'metrics'/'All_Evaluation_Summaries.csv',index=False)
    details.to_csv(OUT/'metrics'/'All_Per_Output_Metrics.csv',index=False)
    folds.to_csv(OUT/'metrics'/'Group_Five_Fold_Results.csv',index=False)
    assignment=df[['S/N']+INPUTS].copy()
    assignment.insert(1,'Group ID',groups+1)
    assignment.insert(2,'Random 80:20',np.where(np.isin(np.arange(len(df)),random_te),'Test','Train'))
    assignment.insert(3,'Group holdout',np.where(np.isin(np.arange(len(df)),group_te),'Test','Train'))
    assignment.insert(4,'Group CV validation fold',fold_assign)
    assignment.to_csv(OUT/'metrics'/'Scenario_Partitions.csv',index=False)
    proof=pd.DataFrame({'Group ID':np.arange(len(unique))+1,'Train scenarios':np.bincount(groups[group_tr],minlength=len(unique)),
                        'Test scenarios':np.bincount(groups[group_te],minlength=len(unique))})
    proof['Shared flag']=((proof['Train scenarios']>0)&(proof['Test scenarios']>0)).astype(int)
    assert proof['Shared flag'].sum()==0
    proof.to_csv(OUT/'metrics'/'Group_Overlap_Proof.csv',index=False)
    best_bundle=joblib.load(OUT/'models'/'group_holdout'/f'{best}.joblib')
    best_bundle['selection']={'criterion':'Highest mean GroupKFold R2, then lowest mean NRMSE and NMAE; fixed hyperparameters',
                              'cv_mean_R2':float(ranking.iloc[0]['Mean R2'])}
    joblib.dump(best_bundle,OUT/'best_model'/'best_model.joblib',compress=3)
    joblib.dump(best_bundle['x_scaler'],OUT/'best_model'/'x_scaler.joblib')
    joblib.dump(best_bundle['y_scaler'],OUT/'best_model'/'y_scaler.joblib')
    manifest={'model_id':best_bundle['model_id'],'model':NAMES[best],'kind':best,'dataset_sha256':sha,
              'training_scenarios':len(group_tr),'test_scenarios':len(group_te),'outputs':216,
              'input_columns':INPUTS,'feature_columns':best_bundle['feature_columns'],'output_columns':outputs,
              'selection':best_bundle['selection'],'normalization':'training output SD, ddof=0','shared_groups':0}
    (OUT/'best_model'/'model_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    pd.DataFrame(integrity,columns=['Check','Observed']).to_csv(OUT/'metrics'/'Dataset_Integrity.csv',index=False)
    (OUT/'training_complete.json').write_text(json.dumps({'best_kind':best,'dataset_sha256':sha,'integrity':integrity,
        'ranking':ranking.to_dict(orient='records'),'holdout':results[results.Split=='group_holdout'].to_dict(orient='records')},indent=2),encoding='utf-8')
    print('TRAINING COMPLETE\n',ranking.to_string(index=False),flush=True)
    print('GROUP HOLDOUT\n',results[results.Split=='group_holdout'].to_string(index=False),flush=True)


if __name__=='__main__':main()
