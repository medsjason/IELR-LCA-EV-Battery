"""Portable inference for corrected-data model bundles. No fitting at inference."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib

INPUTS=['Aluminium(kg)','Copper(kg)','Argon(kg)','Electricity_Input(kW/h)',
        'Aluminium_Recycled(kg)','Aluminium_Disposal(kg)','Aluminium_Scrap(kg)',
        'Copper_Recycled(kg)','Copper_Disposal(kg)','Copper_Scrap(kg)','Burdened','Electricity','Solar']
INTERACTIONS=[('electricity_x_grid',3,11),('electricity_x_solar',3,12),
              ('aluminium_x_burdened',0,10),('copper_x_burdened',1,10)]
FEATURES=INPUTS+[i[0] for i in INTERACTIONS]


def features(raw,enhanced=False):
    raw=np.asarray(raw,dtype=float)
    if raw.ndim!=2 or raw.shape[1]!=13 or not np.isfinite(raw).all():
        raise ValueError('Supply finite values for all 13 original input columns.')
    return np.column_stack([raw,*[raw[:,a]*raw[:,b] for _,a,b in INTERACTIONS]]) if enhanced else raw


def make_mlp(input_size=13,output_size=216):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(input_size,128),nn.ReLU(),nn.Dropout(.10),
                         nn.Linear(128,256),nn.ReLU(),nn.Dropout(.10),
                         nn.Linear(256,128),nn.ReLU(),nn.Linear(128,output_size))


def predict(bundle,raw):
    x=bundle['x_scaler'].transform(features(raw,bundle['uses_interactions']))
    if bundle['model_kind']=='MLP':
        import torch
        torch.set_num_threads(2)
        net=make_mlp(x.shape[1],len(bundle['output_columns']))
        net.load_state_dict({k:torch.as_tensor(v) for k,v in bundle['state_dict'].items()})
        net.eval()
        with torch.no_grad():p=net(torch.tensor(x,dtype=torch.float32)).numpy()
    else:
        with joblib.parallel_backend('threading'):
            p=bundle['model'].predict(x)
    result=bundle['y_scaler'].inverse_transform(p)
    if not np.isfinite(result).all():raise ValueError('Non-finite prediction.')
    return result


def predict_payload(bundle,payload):
    if not isinstance(payload,dict):raise ValueError('JSON body must be an object containing 13 input values.')
    row=[float(payload[name]) for name in bundle['input_columns']]
    result=predict(bundle,[row])[0]
    return {'model':bundle['model_name'],'modelId':bundle['model_id'],
            'outputs':{n:float(v) for n,v in zip(bundle['output_columns'],result)}}


def main():
    import argparse
    parser=argparse.ArgumentParser()
    home=Path(__file__).resolve().parent
    parser.add_argument('--model',default=str(home/('best_model.joblib' if (home/'best_model.joblib').exists() else 'model.joblib')))
    parser.add_argument('--inputs',required=True,help='JSON object or CSV with the 13 original input headers')
    parser.add_argument('--output',default='predictions.csv')
    args=parser.parse_args()
    bundle=joblib.load(args.model)
    source=Path(args.inputs)
    frame=pd.DataFrame([json.loads(source.read_text())]) if source.suffix.lower()=='.json' else pd.read_csv(source)
    result=predict(bundle,frame[bundle['input_columns']].to_numpy())
    pd.DataFrame(result,columns=bundle['output_columns']).to_csv(args.output,index=False)
    print(bundle['model_id'],result.shape,args.output)


if __name__=='__main__':main()
