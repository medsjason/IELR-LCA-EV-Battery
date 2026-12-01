"""Independent arithmetic, leakage, saved-inference and workbook verification."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import joblib
from openpyxl import load_workbook
from model_runtime import INPUTS,features,predict

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/experiment'
DATASET=ROOT/'data/final_lca_ml_dataset.csv'


def main():
    df=pd.read_csv(DATASET);raw=df[INPUTS].to_numpy();y=df.iloc[:,14:].to_numpy()
    config=json.loads((OUT/'run_configuration.json').read_text())
    assert config['dataset_sha256']==hashlib.sha256(DATASET.read_bytes()).hexdigest()
    results=pd.read_csv(OUT/'metrics'/'All_Evaluation_Summaries.csv')
    details=pd.read_csv(OUT/'metrics'/'All_Per_Output_Metrics.csv')
    archive=np.load(OUT/'predictions'/'all_evaluation_predictions.npz')
    assignments=pd.read_csv(OUT/'metrics'/'Scenario_Partitions.csv')
    assert len(results)==41 and len(details)==41*216
    grouped_validation=[]
    for split in results.Split.unique():
        tr,te=archive[f'{split}_train'],archive[f'{split}_test']
        assert not set(tr)&set(te) and sorted(np.r_[tr,te])==list(range(1000))
        if split.startswith('group'):
            assert not set(map(tuple,raw[tr])).intersection(map(tuple,raw[te]))
        if split.startswith('group_fold_'):grouped_validation.extend(te)
        for _,row in results[results.Split==split].iterrows():
            p=archive[f'{split}_{row.Kind}'];err=y[te]-p;sd=y[tr].std(axis=0,ddof=0)
            r2=1-(err**2).sum(axis=0)/((y[te]-y[te].mean(axis=0))**2).sum(axis=0)
            rmse=np.sqrt((err**2).mean(axis=0));mae=np.abs(err).mean(axis=0)
            observed=np.column_stack([r2,rmse,mae,sd,rmse/sd,mae/sd])
            d=details[(details.Split==split)&(details.Model==row.Model)]
            np.testing.assert_allclose(observed,d[['R2','RMSE','MAE','Training SD (ddof=0)','NRMSE','NMAE']].to_numpy(),rtol=1e-9,atol=1e-12)
            np.testing.assert_allclose([r2.mean(),np.median(r2),r2.min(),(rmse/sd).mean(),(mae/sd).mean()],
                                       row[['Mean R2','Median R2','Minimum R2','Mean NRMSE','Mean NMAE']].to_numpy(dtype=float),rtol=1e-10,atol=1e-12)
            b=joblib.load(OUT/'models'/split/f'{row.Kind}.joblib')
            np.testing.assert_array_equal(tr,b['train_indices']);np.testing.assert_array_equal(te,b['test_indices'])
            np.testing.assert_allclose(b['x_scaler'].mean_,features(raw[tr],row.Kind=='IELR').mean(axis=0),rtol=1e-12,atol=1e-12)
            np.testing.assert_allclose(b['y_scaler'].scale_,sd,rtol=1e-12,atol=0)
            assert int(b['x_scaler'].n_samples_seen_)==len(tr)==int(b['y_scaler'].n_samples_seen_)
    assert sorted(grouped_validation)==list(range(1000))
    print('PASS all 41 fresh fits: independent metrics, scaling, partitions and zero group overlap.',flush=True)
    ranking=pd.read_csv(OUT/'metrics'/'Group_CV_Model_Ranking.csv')
    for _,r in ranking.iterrows():
        folds=results[(results.Kind==r.Kind)&results.Split.str.startswith('group_fold_')]
        for c in ['Mean R2','Mean NRMSE','Mean NMAE']:
            np.testing.assert_allclose(r[c],folds[c].mean(),rtol=1e-10,atol=1e-12)
            np.testing.assert_allclose(r[c+' SD'],folds[c].std(ddof=1),rtol=1e-9,atol=1e-12)
    best=joblib.load(OUT/'best_model'/'best_model.joblib')
    assert best['model_kind']==ranking.Kind.iloc[0]
    np.testing.assert_allclose(predict(best,raw[best['test_indices']]),archive[f'group_holdout_{best["model_kind"]}'],rtol=1e-12,atol=1e-12)
    # Every compared model package is checked against its stored group-holdout predictions.
    for kind in ['LR','IELR','RF','MLP','XGB']:
        b=joblib.load(OUT/'models'/'group_holdout'/f'{kind}.joblib')
        np.testing.assert_allclose(predict(b,raw[b['test_indices']]),archive[f'group_holdout_{kind}'],rtol=1e-12,atol=1e-12)
    print('PASS group-CV ranking and saved inference for all five compared models.',flush=True)
    payload=json.loads((OUT/'report_data.json').read_text())
    # Compare exported numerical tables to authoritative report JSON by header names.
    mappings={
      'Corrected_Five_Model_Comparison.xlsx':{'Five-model comparison':'random_summary','All 216 outputs per model':'random_outputs'},
      'Corrected_Group_Aware_Validation.xlsx':{'Model ranking':'ranking','Group holdout':'group_summary','Five group folds':'group_cv','Group holdout outputs':'group_outputs','Group overlap proof':'proof','Scenario partitions':'partitions'},
      'Best_Model_Performance.xlsx':{'Best model holdouts':'best_evaluations','Cross-validation summary':'best_cv_summary','Individual folds':'best_cv','Best 216 output metrics':'best_outputs'},
      'IELR_Feature_Interpretation_Corrected.xlsx':{'Interaction summary':'interaction_summary','Four interaction coefficients':'interactions','Original-unit coefficients':'coef_original','Scaled coefficients':'coef_scaled','Input scaling':'feature_scaling','Output scaling':'output_scaling','Rank diagnostics':'rank','Interpretation':'interpretation'},
      'Best_Model_API_Verification.xlsx':{'Verification summary':'api_summary','All 216 outputs':'api_detail','Reference inputs':'api_reference'},
      'Corrected_Dataset_Integrity.xlsx':{'Dataset integrity':'integrity'}}
    for filename,tabs in mappings.items():
        wb=load_workbook(OUT/filename,data_only=True)
        for tab,key in tabs.items():
            source=payload[key];headers=[c.value for c in wb[tab][5]]
            source_indices=[source[0].index(h) for h in headers]
            for i,row in enumerate(source[1:],6):
                for j,k in enumerate(source_indices,1):
                    expected,observed=row[k],wb[tab].cell(i,j).value
                    if isinstance(expected,(int,float)):np.testing.assert_allclose(observed,expected,rtol=1e-12,atol=1e-14)
                    else:assert observed==expected,(filename,tab,i,j)
        assert not any(c.data_type=='e' for s in wb for row in s for c in row),filename
        print('PASS exported workbook:',filename,flush=True)
    api=pd.read_csv(OUT/'metrics'/'Best_Model_API_Verification.csv')
    assert api.Match.sum()==216 and api['Absolute difference'].max()==0
    # Check raw and standardized coefficients reconstruct the same predictor.
    a=np.asarray(payload['coef_scaled'][1:],dtype=object);b=np.asarray(payload['coef_original'][1:],dtype=object)
    f=np.asarray(payload['feature_scaling'][1:],dtype=object);o=np.asarray(payload['output_scaling'][1:],dtype=object)
    np.testing.assert_allclose(b[:,2:].astype(float),a[:,2:].astype(float)*o[:,2].astype(float)[:,None]/f[:,3].astype(float)[None,:],rtol=1e-12,atol=0)
    assert len(list((OUT/'plots').glob('*.png')))>=25
    (OUT/'VERIFICATION_PASSED.txt').write_text('PASS: 41 fits, all numerical metrics, train-only scalers, group partitions, five model inference paths, six exported workbooks, 216 API matches and coefficient transformations.\n',encoding='utf-8')
    print('ALL CHECKS PASSED',flush=True)


if __name__=='__main__':main()
