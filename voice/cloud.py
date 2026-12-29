"""Memory-mapped SimCSE for a small CPU server."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import json, threading
from routing import route
import numpy as np
from tokenizers import BertWordPieceTokenizer
from vosk import Model, KaldiRecognizer, SetLogLevel
from flask import Flask, request, send_from_directory
from waitress import serve

def norm(x,weights):
    return (x-x.mean(-1,keepdims=True))/np.sqrt(x.var(-1,keepdims=True)+1e-12)*weights['scale']+weights['bias']

def dense(x,p):
    return x @ p['kernel'] + p['bias']

def softmax(x):
    e=np.exp(x-x.max(-1,keepdims=True))
    return e/e.sum(-1,keepdims=True)

def predict(text):
    ids=tok.encode(text).ids
    e=bert['embeddings']
    x=norm(e['word_embeddings']['embedding'][ids]+e['position_embeddings']['embedding'][:len(ids)]+e['token_type_embeddings']['embedding'][0],e['LayerNorm'])
    for i in range(12):
        layer=bert['encoder']['layer'][str(i)]
        att=layer['attention']
        q,k,v=[dense(x,att['self'][name]).reshape(-1,12,64).transpose(1,0,2) for name in ('query','key','value')]
        context=(softmax(q@k.transpose(0,2,1)/8)@v).transpose(1,0,2).reshape(-1,768)
        x=norm(x+dense(context,att['output']['dense']),att['output']['LayerNorm'])
        h=dense(x,layer['intermediate']['dense'])
        h=h*.5*(1+erf(h/np.float32(2**.5)))
        x=norm(x+dense(h,layer['output']['dense']),layer['output']['LayerNorm'])
    z=A@x[0]
    scores=softmax(8*(W@z)/np.linalg.norm(z))
    return [dict(label=labels[i],score=round(float(scores[i])*100,2)) for i in scores.argsort()[::-1][:3]]

def load(data):
    return {k:load(v) if isinstance(v,dict) else np.load(v,mmap_mode='r') for k,v in data.items()}

from scipy.special import erf
bert=load(json.load(open('weights.json')))
head=np.fromfile('head.bin',dtype='<f4')
A=head[:128*768].reshape(128,768)
W=head[128*768:].reshape(21,128)
labels=json.load(open('labels.json'))
tok=BertWordPieceTokenizer('vocab.txt')
tok.enable_truncation(max_length=48)
SetLogLevel(-1)
speech=Model('vosk-model-small-en-us-0.15')
app=Flask(__name__,static_folder=None)
app.config['MAX_CONTENT_LENGTH']=512000
lock=threading.Lock()

@app.get('/health')
def health():
    return dict(status='ready',checkpoint=170,intents=len(labels)+1, model_intents=len(labels))

@app.post('/speech')
@app.post('/predict')
def classify():
    if not lock.acquire(False):
        return {'error':'Server busy. Try again shortly.'},429
    try:
        if request.path=='/speech':
            raw=request.get_data()
            if request.mimetype!='application/octet-stream' or not raw or len(raw)%2:
                return {'error':'Invalid audio.'},400
            rec=KaldiRecognizer(speech,16000)
            rec.AcceptWaveform(raw)
            text=json.loads(rec.FinalResult())['text']
        else:
            text=request.get_json(silent=True)
        if not isinstance(text,str) or not 0<len(text.strip())<=300:
            return {'error':'Speak clearly or type a short request.'},400
        return dict(text=text.strip(),results=route(text.strip(), predict))
    finally:
        lock.release()

@app.get('/')
@app.get('/<path:path>')
def site(path='index.html'):
    return send_from_directory('dist',path)

if __name__=='__main__':
    serve(app,host='0.0.0.0',port=int(os.getenv('PORT','10000')),threads=3,max_request_body_size=512000)

