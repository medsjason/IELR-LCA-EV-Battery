"""Local HTTP interface for predictions from a fitted LCA surrogate model."""
from pathlib import Path
import argparse
import json
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import joblib
from model_runtime import predict_payload


def handler_for(bundle):
    class Handler(BaseHTTPRequestHandler):
        def send_json(self,obj,status=200):
            body=json.dumps(obj,allow_nan=False).encode()
            self.send_response(status);self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
        def do_GET(self):
            if self.path=='/api/metadata':
                self.send_json({'model':bundle['model_name'],'modelId':bundle['model_id'],
                                'input_columns':bundle['input_columns'],'outputCount':len(bundle['output_columns']),
                                'dataset_sha256':bundle['dataset_sha256']})
            else:self.send_json({'error':'Use GET /api/metadata or POST /api/predict'},404)
        def do_POST(self):
            if self.path!='/api/predict':self.send_json({'error':'Not found'},404);return
            try:
                body=json.loads(self.rfile.read(int(self.headers.get('Content-Length',0))))
                self.send_json(predict_payload(bundle,body))
            except (ValueError,KeyError,TypeError) as exc:self.send_json({'error':str(exc)},400)
        def log_message(self,*args):pass
    return Handler


def main():
    parser=argparse.ArgumentParser()
    home=Path(__file__).resolve().parent
    parser.add_argument('--model',default=str(home/('best_model.joblib' if (home/'best_model.joblib').exists() else 'model.joblib')))
    parser.add_argument('--port',type=int,default=8001)
    args=parser.parse_args()
    bundle=joblib.load(args.model)
    server=ThreadingHTTPServer(('127.0.0.1',args.port),handler_for(bundle))
    print(f'{bundle["model_name"]}: http://127.0.0.1:{args.port}',flush=True)
    server.serve_forever()


if __name__=='__main__':main()
