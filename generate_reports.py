"""Regenerate plots, interpretation, integrity and package-API evidence."""
from pathlib import Path
import json
import shutil
import threading
from urllib.request import Request,urlopen
from http.server import ThreadingHTTPServer
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from model_runtime import INPUTS,FEATURES,features,predict,predict_payload
from model_api import handler_for

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/experiment'
DATASET=ROOT/'data/final_lca_ml_dataset.csv'


def matrix(frame):return [frame.columns.tolist()]+frame.astype(object).where(pd.notna(frame),None).values.tolist()


def save_figure(fig,name):
    fig.savefig(OUT/'plots'/f'{name}.png',dpi=250,facecolor='white')
    fig.savefig(OUT/'plots'/f'{name}.pdf',facecolor='white')
    plt.close(fig)


def diagnostics(true,pred,name,standard=None):
    a,p=true.ravel(),pred.ravel();unit='mixed environmental units'
    if standard is not None:
        mean,sd=standard;a=((true-mean)/sd).ravel();p=((pred-mean)/sd).ravel();unit='training-standardized output'
    residual=a-p
    note=f'Exploratory pooled view: {true.shape[0]} scenarios x 216 outputs. Use output-specific metrics as quantitative evidence.'
    if standard is None:note+='\nEnvironmental units differ across outputs; totals are not pooled into a physical error score.'
    for kind,title in [('Actual_vs_Predicted','Actual versus predicted'),('Residuals_vs_Predicted','Residuals versus predicted'),('Residual_Histogram','Residual-frequency distribution')]:
        fig,ax=plt.subplots(figsize=(10,7));fig.subplots_adjust(bottom=.21,top=.88)
        if kind=='Actual_vs_Predicted':
            ax.scatter(a,p,s=10,alpha=.24,c='#275f91',edgecolors='none',rasterized=True)
            lo,hi=min(a.min(),p.min()),max(a.max(),p.max());ax.plot([lo,hi],[lo,hi],'--',c='#b5453f',lw=1.2)
            ax.set(xlabel=f'Actual ({unit})',ylabel=f'Predicted ({unit})')
        elif kind=='Residuals_vs_Predicted':
            ax.scatter(p,residual,s=10,alpha=.24,c='#275f91',edgecolors='none',rasterized=True)
            ax.axhline(0,c='#b5453f',ls='--',lw=1.2);ax.set(xlabel=f'Predicted ({unit})',ylabel=f'Actual - predicted ({unit})')
        else:
            lim=float(np.max(np.abs(residual)));ax.hist(residual,bins=np.linspace(-lim,lim,81),color='#275f91',edgecolor='white',linewidth=.4)
            ax.axvline(0,c='#b5453f',ls='--',lw=1.2);ax.set_yscale('log')
            ax.set(xlabel=f'Actual - predicted ({unit})',ylabel='Frequency (log count scale)')
        ax.set_title(f'{name.replace("_"," ")}: {title}',pad=15);ax.grid(alpha=.15)
        fig.text(.125,.06,note,fontsize=9,color='#49545f')
        save_figure(fig,f'{name}_{kind}')


def main():
    complete=json.loads((OUT/'training_complete.json').read_text());config=json.loads((OUT/'run_configuration.json').read_text())
    best=complete['best_kind'];bundle=joblib.load(OUT/'best_model'/'best_model.joblib')
    model_id=bundle['model_id']
    df=pd.read_csv(DATASET);names=bundle['output_columns'];y=df[names].to_numpy();raw=df[INPUTS].to_numpy()
    archive=np.load(OUT/'predictions'/'all_evaluation_predictions.npz')
    summaries=pd.read_csv(OUT/'metrics'/'All_Evaluation_Summaries.csv')
    details=pd.read_csv(OUT/'metrics'/'All_Per_Output_Metrics.csv')
    ranking=pd.read_csv(OUT/'metrics'/'Group_CV_Model_Ranking.csv')
    assignments=pd.read_csv(OUT/'metrics'/'Scenario_Partitions.csv')
    proof=pd.read_csv(OUT/'metrics'/'Group_Overlap_Proof.csv')
    integrity=pd.read_csv(OUT/'metrics'/'Dataset_Integrity.csv')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.right':False,'axes.spines.top':False,'axes.titleweight':'bold'})
    kinds=['LR','IELR','RF','MLP','XGB']
    for kind in kinds:
        te=archive['random_80_20_test'];diagnostics(y[te],archive[f'random_80_20_{kind}'],f'Random_80_20_{kind}')
        print('Rendered random split diagnostics',kind,flush=True)
    tr,te=archive['group_holdout_train'],archive['group_holdout_test']
    pred=archive[f'group_holdout_{best}']
    diagnostics(y[te],pred,f'Best_{best}_Group_Holdout')
    diagnostics(y[te],pred,f'Best_{best}_Group_Holdout_Standardized',(y[tr].mean(axis=0),y[tr].std(axis=0,ddof=0)))
    for split in ['random_80_20','group_holdout']:
        f=summaries[summaries.Split==split]
        fig,ax=plt.subplots(figsize=(9,5));ax.bar(f.Model,f['Mean R2'],color=['#8195A8','#216B57','#8195A8','#8195A8','#8195A8'])
        ax.set(ylabel='Mean output-specific R2',ylim=(0,1.02),title=split.replace('_',' ')+': corrected-data comparison')
        ax.tick_params(axis='x',rotation=15)
        for i,v in enumerate(f['Mean R2']):ax.text(i,v+.008,f'{v:.6f}',ha='center',fontsize=9)
        fig.tight_layout();save_figure(fig,f'{split}_Five_Model_R2')
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for ax,c in zip(axes,['Mean NRMSE','Mean NMAE']):
        ax.bar(ranking.Model,ranking[c],color='#275f91');ax.set(ylabel=c,title='GroupKFold: '+c);ax.tick_params(axis='x',rotation=25);ax.set_yscale('log')
    fig.tight_layout();save_figure(fig,'Group_CV_Normalized_Errors')
    folds=summaries[summaries.Split.str.startswith('group_fold_')].copy();folds['Fold']=folds.Split.str[-1].astype(int)
    fig,ax=plt.subplots(figsize=(10,6))
    for kind in kinds:
        f=folds[folds.Kind==kind].sort_values('Fold');ax.plot(f.Fold,f['Mean R2'],marker='o',label=f.Model.iloc[0])
    ax.set(xlabel='GroupKFold validation fold',ylabel='Mean output-specific R2',xticks=range(1,6),title='Five-fold group-aware validation: corrected dataset')
    ax.legend(frameon=False);ax.grid(alpha=.15);fig.tight_layout();save_figure(fig,'Five_Fold_Group_CV_R2')
    for kind in ['RF','XGB']:
        b=joblib.load(OUT/'models'/'random_80_20'/f'{kind}.joblib')
        importance=b['model'].feature_importances_ if kind=='RF' else np.mean([m.feature_importances_ for m in b['model'].estimators_],axis=0)
        imp=pd.DataFrame({'Feature':INPUTS,'Importance':importance}).sort_values('Importance')
        imp.to_csv(OUT/'metrics'/f'{kind}_Feature_Importance.csv',index=False)
        fig,ax=plt.subplots(figsize=(10,6));ax.barh(imp.Feature,imp.Importance,color='#275f91');ax.set(title=f'{kind}: original-input feature importance',xlabel='Estimator feature importance')
        fig.tight_layout();save_figure(fig,f'{kind}_Feature_Importance')
    for split in ['random_80_20','group_holdout']:
        loss=pd.read_csv(OUT/'models'/split/'MLP_loss.csv')
        fig,ax=plt.subplots(figsize=(9,5));ax.plot(loss.Epoch,loss.iloc[:,1],label='Training');ax.plot(loss.Epoch,loss.iloc[:,2],label='Held-out diagnostic only')
        ax.set(xlabel='Epoch',ylabel='Scaled output MSE',yscale='log',title=f'MLP {split}: fixed 500 epochs, no early stopping');ax.legend(frameon=False)
        fig.tight_layout();save_figure(fig,f'MLP_{split}_Loss')
    residual=y[te]-pred
    long=pd.DataFrame({'S/N':np.repeat(df.iloc[te]['S/N'].to_numpy(),216),'Output':np.tile(names,len(te)),
                       'Actual':y[te].ravel(),'Predicted':pred.ravel(),'Residual (actual-predicted)':residual.ravel(),
                       'Training SD (ddof=0)':np.tile(y[tr].std(axis=0),len(te)),
                       'Residual / training SD':(residual/y[tr].std(axis=0)).ravel()})
    long.to_csv(OUT/'predictions'/'Best_Model_Group_Holdout_Residuals.csv',index=False)

    # IELR interpretation is included even if another model were to win.
    lr=joblib.load(OUT/'models'/'group_holdout'/'IELR.joblib')
    co=lr['model'].coef_;xs,ys=lr['x_scaler'],lr['y_scaler']
    original=co*ys.scale_[:,None]/xs.scale_[None,:]
    intercept=ys.mean_+ys.scale_*lr['model'].intercept_-original@xs.mean_
    scaled_df=pd.DataFrame(co,columns=FEATURES);scaled_df.insert(0,'Scaled intercept',lr['model'].intercept_);scaled_df.insert(0,'Output',names)
    original_df=pd.DataFrame(original,columns=FEATURES);original_df.insert(0,'Original-unit intercept',intercept);original_df.insert(0,'Output',names)
    interaction=pd.DataFrame({'Output':names})
    inter_summary=[]
    for i,f in enumerate(FEATURES[13:],13):
        interaction[f+' (scaled)']=co[:,i];interaction[f+' (original units)']=original[:,i]
        tol=1e-10*max(1,float(np.abs(co[:,i]).max()))
        inter_summary.append([f,float(np.abs(co[:,i]).mean()),float(np.abs(co[:,i]).max()),int((co[:,i]>tol).sum()),int((co[:,i]<-tol).sum()),int((np.abs(co[:,i])<=tol).sum()),tol])
    feature_scaling=pd.DataFrame({'Order':np.arange(1,18),'Feature':FEATURES,'Training mean':xs.mean_,'Training SD (ddof=0)':xs.scale_})
    out_scaling=pd.DataFrame({'Output':names,'Training mean':ys.mean_,'Training SD (ddof=0)':ys.scale_})
    sv=np.linalg.svd(xs.transform(features(raw[tr],True)),compute_uv=False)
    rank=int(np.linalg.matrix_rank(xs.transform(features(raw[tr],True))))
    reconstructed=features(raw[te],True)@original.T+intercept
    normdiff=float(np.max(np.abs((reconstructed-archive['group_holdout_IELR'])/ys.scale_)))
    assert normdiff<1e-8
    rank_data=[['Feature columns',17],['Stored model rank',int(lr['model'].rank_)],['Independent matrix rank',rank],['Dependent feature directions',17-rank],['Original-unit reconstruction max error / training SD',normdiff]]
    for label,f in [('IELR_Interaction_Coefficients',interaction),('IELR_All_Scaled_Coefficients',scaled_df),('IELR_All_Original_Unit_Coefficients',original_df)]:f.to_csv(OUT/'metrics'/f'{label}.csv',index=False)

    # Test the packaged HTTP API on a private ephemeral port; do not switch the existing website.
    ref={'Aluminium(kg)':3.684,'Copper(kg)':2.105,'Argon(kg)':.01784,'Electricity_Input(kW/h)':.624,
         'Aluminium_Recycled(kg)':3.15,'Aluminium_Disposal(kg)':.35,'Aluminium_Scrap(kg)':.184,
         'Copper_Recycled(kg)':1.9,'Copper_Disposal(kg)':.1,'Copper_Scrap(kg)':.105,'Burdened':1,'Electricity':1,'Solar':0}
    bdir=OUT/'best_model'
    for code in ['model_runtime.py','model_api.py']:
        shutil.copyfile(ROOT/code,bdir/code)
    (bdir/'reference_inputs.json').write_text(json.dumps(ref,indent=2),encoding='utf-8')
    # Construct the offline feature row directly, independently of the HTTP runtime helper.
    raw_reference=np.array([[ref[f] for f in INPUTS]],dtype=float)
    r=raw_reference[0]
    independent_features=np.array([[*r,r[3]*r[11],r[3]*r[12],r[0]*r[10],r[1]*r[10]]]) if bundle['uses_interactions'] else raw_reference
    offline=(bundle['y_scaler'].inverse_transform(bundle['model'].predict(bundle['x_scaler'].transform(independent_features)))[0]
             if best!='MLP' else predict(bundle,raw_reference)[0])
    server=ThreadingHTTPServer(('127.0.0.1',0),handler_for(joblib.load(bdir/'best_model.joblib')))
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    endpoint=f'http://127.0.0.1:{server.server_port}/api/predict'
    try:
        req=Request(endpoint,data=json.dumps(ref).encode(),headers={'Content-Type':'application/json'})
        with urlopen(req,timeout=30) as r:api=json.load(r)
    finally:server.shutdown();server.server_close();thread.join()
    api_pred=np.array([api['outputs'][n] for n in names]);dif=np.abs(api_pred-offline);allowed=1e-12+1e-12*np.abs(offline)
    assert (dif<=allowed).all() and api['modelId']==model_id
    api_detail=pd.DataFrame({'Output':names,'Offline':offline,'Packaged HTTP API':api_pred,'Absolute difference':dif,'Allowed difference':allowed,'Match':(dif<=allowed).astype(int)})
    api_detail.to_csv(OUT/'metrics'/'Best_Model_API_Verification.csv',index=False)
    api_summary=[['Model',bundle['model_name']],['Saved model ID',model_id],['API model ID',api['modelId']],['Matching outputs',int((dif<=allowed).sum())],
                 ['Exactly equal outputs',int((dif==0).sum())],['Maximum absolute difference',float(dif.max())],['Relative tolerance',1e-12],['Absolute tolerance',1e-12],
                 ['Result','PASS'],['API scope','Standalone packaged API on a private temporary local port; existing website not replaced.']]
    methods=[['Dataset',DATASET.name],['Dataset SHA256',config['dataset_sha256']],['Population','1000 corrected scenarios; 13 inputs; 216 outputs. Nineteen scenario outputs supplied at screenshot precision.'],
             ['Model settings','Original fixed hyperparameters. See run_configuration.json for complete settings and software versions.'],
             ['Random holdout','train_test_split(test_size=0.2, random_state=42); same row-index convention as original comparison.'],
             ['Grouping','Exact numeric tuple of all 13 original inputs, with no rounding or output-based grouping.'],
             ['Group holdout','GroupShuffleSplit(test_size=0.2, random_state=42); proportion is of groups. Zero shared complete-input groups.'],
             ['Group CV','All five models: GroupKFold(n_splits=5), shuffle=False; fresh fits and training-only scalers in every fold.'],
             ['Best-model selection','Highest mean GroupKFold R2; ties resolved by lower mean NRMSE then NMAE. This is a descriptive comparison of fixed models, not a nested tuned evaluation.'],
             ['CV and holdout scope','GroupKFold uses the full dataset, including holdout groups in other training folds. Do not describe these as two independent untouched validations.'],
             ['Normalization','Per-output RMSE or MAE divided by that split/fold unscaled training output SD, ddof=0; unweighted mean across 216 outputs.'],
             ['Scalers','StandardScaler for X and Y, fitted training rows only; outputs inverse-transformed before scoring.'],
             ['IELR interactions','Electricity input x grid; electricity input x solar; aluminium x burdened; copper x burdened.'],
             ['Linear estimator','Ordinary LinearRegression with intercept; no Ridge or regularization.'],
             ['MLP','Original PyTorch 128/256/128 architecture and dropout 0.1/0.1; fixed 500 epochs, batch 32, Adam lr 0.001. Held-out loss is diagnostic only; no early stopping.'],
             ['Sensitivity','Selected model: separate random five-fold KFold(shuffle=True, random_state=42) and 70:30 split random_state=42.'],
             ['Best saved fit','Package retains the selected model fitted on the group-holdout training rows. No full-data refit is assigned holdout metrics.'],
             ['Figures','Raw pooled plots are exploratory because output units differ. Additional standardized plots are provided for the best group-holdout model.'],
             ['Precision','The 19 corrected rows retain screenshot-rounded outputs. All source corrections and original 981 other rows are preserved.'],
             ['Prior results','All previous results belong to the old dataset and remain separately saved. No old predictions were reused in new comparisons.'],
             ['External cases','Existing Kumar and S0-S5 reference results are retained as historical evidence. Complete machine-readable 13-input external configurations are needed to rerun those cases for the new model; old predictions are not relabelled as new.'],
             ['Existing platform','The running historical website has not been changed by this retraining. Use the packaged API/CLI for the corrected-data model.'],
             ['Date','2026-11-19 (Australia/Brisbane)']]
    interpretation=[['Scaled model','z_y = intercept_scaled + coef_scaled @ ((features - mean_x) / SD_x).'],
                    ['Original-unit slopes','beta[k,j] = SD_y[k] * coef_scaled[k,j] / SD_x[j].'],
                    ['Original-unit intercept','mean_y[k] + SD_y[k]*intercept_scaled[k] - sum_j(beta[k,j]*mean_x[j]).'],
                    ['Dependencies','Material total = recycled + disposal + scrap; grid + solar = 1; electricity input = electricity x grid + electricity x solar.'],
                    ['Identifiability','Individual coefficients are not uniquely identifiable under dependent predictors; no causal or unique feature-importance claim.'],
                    ['Physical interpretation','Explicit products represent joint electricity-source and material-accounting relationships. Performance supports the representation on this dataset.'],
                    ['Units','Original-unit slope is output-unit per feature-unit. Scaled coefficients are dimensionless. Electricity_Input(kW/h) is a legacy header for kWh.'],
                    ['Sign threshold','1e-10 * max(1, maximum absolute scaled coefficient) for each interaction. Raw fitted coefficients remain unchanged.'],
                    ['Fit','New corrected-data IELR group-holdout fit; scalers learned on its training rows only.']]
    best_evals=summaries[(summaries.Kind==best)&summaries.Split.isin(['random_80_20','group_holdout','sensitivity_70_30'])]
    bestcv=summaries[(summaries.Kind==best)&summaries.Split.str.contains('fold_')]
    bestcvagg=[]
    for family,prefix in [('Group-aware five-fold','group_fold_'),('Random five-fold','random_fold_')]:
        f=bestcv[bestcv.Split.str.startswith(prefix)]
        for stat in ['Mean','Sample SD']:
            bestcvagg.append([family,stat,*[float(f[c].mean() if stat=='Mean' else f[c].std(ddof=1)) for c in ['Mean R2','Mean NRMSE','Mean NMAE']]])
    payload={'random_summary':matrix(summaries[summaries.Split=='random_80_20']),
             'random_outputs':matrix(details[details.Split=='random_80_20']),
             'group_summary':matrix(summaries[summaries.Split=='group_holdout']),
             'group_outputs':matrix(details[details.Split=='group_holdout']),
             'ranking':matrix(ranking),'group_cv':matrix(folds),'partitions':matrix(assignments),'proof':matrix(proof),
             'best_evaluations':matrix(best_evals),'best_cv':matrix(bestcv),
             'best_cv_summary':[['Evaluation','Statistic','Mean R2','Mean NRMSE','Mean NMAE']]+bestcvagg,
             'best_outputs':matrix(details[(details.Split=='group_holdout')&(details.Model==bundle['model_name'])]),
             'integrity':matrix(integrity),'method':[['Setting','Definition / evidence']]+methods,
             'interactions':matrix(interaction),'coef_scaled':matrix(scaled_df),'coef_original':matrix(original_df),
             'interaction_summary':[['Feature','Mean absolute scaled coefficient','Maximum absolute scaled coefficient','Positive outputs','Negative outputs','Near-zero outputs','Sign threshold']]+inter_summary,
             'feature_scaling':matrix(feature_scaling),'output_scaling':matrix(out_scaling),
             'rank':[['Check','Value']]+rank_data,'interpretation':[['Topic','Explanation']]+interpretation,
             'api_summary':[['Check','Result']]+api_summary,'api_detail':matrix(api_detail),
             'api_reference':[['Order','Input','Value']]+[[i+1,f,ref[f]] for i,f in enumerate(INPUTS)],
             'best_kind':best,'best_name':bundle['model_name'],'model_id':model_id}
    (OUT/'report_data.json').write_text(json.dumps(payload,indent=2,allow_nan=False),encoding='utf-8')
    print('REPORT DATA READY:',bundle['model_name'],'API matches',int((dif<=allowed).sum()),'rank',rank,flush=True)


if __name__=='__main__':main()
