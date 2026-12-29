"""Local-only speech recognition and SimCSE / MAML inference."""
from routing import route
import hashlib
import json
import os
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock
import urllib.request
import zipfile

import torch
import torch.nn.functional as F
from transformers import BertModel, BertTokenizerFast
from vosk import Model, KaldiRecognizer, SetLogLevel

ROOT = Path(__file__).resolve().parent
NAME = 'SimCSE_MAML_best.pt'
DIGEST = '7c6efa965c352ff9ae0f928a5abd6000145b4b6a4722184431010316f288e48a'
ASR = 'vosk-model-small-en-us-0.15'
lock = Lock()


class Engine:
    def __init__(self):
        file = next((p for p in (ROOT / NAME, Path.home() / 'Downloads' / NAME) if p.exists()), None)
        if not file or hashlib.sha256(file.read_bytes()).hexdigest() != DIGEST:
            raise SystemExit(f'Place the original step-170 {NAME} in {ROOT} or Downloads.')
        ck = torch.load(file, map_location='cpu', weights_only=True)
        self.labels = ck['labels']
        self.a = ck['adapted_projection']
        self.w = ck['adapted_head']
        self.length = ck['max_length']
        assert ck['step'] == 170 and self.w.shape == (21, 128)
        path = os.getenv('SIM_PATH', ck['encoder'])
        torch.set_num_threads(min(4, torch.get_num_threads()))
        self.tokenizer = BertTokenizerFast.from_pretrained(path)
        self.encoder = BertModel.from_pretrained(path).eval()
        SetLogLevel(-1)
        if not (ROOT / ASR).exists():
            archive = ROOT / (ASR + '.zip')
            urllib.request.urlretrieve('https://alphacephei.com/vosk/models/' + archive.name, archive)
            if hashlib.sha256(archive.read_bytes()).hexdigest() != '30f26242c4eb449f948e42cb302dd7a686cb29a3423a8367f99ff41780942498':
                raise SystemExit('Speech model download failed verification.')
            with zipfile.ZipFile(archive) as z:
                z.extractall(ROOT)
            archive.unlink()
        self.speech = Model(str(ROOT / ASR))

    def transcribe(self, pcm):
        rec = KaldiRecognizer(self.speech, 16000)
        rec.AcceptWaveform(pcm)
        return json.loads(rec.FinalResult())['text'].strip()

    @torch.inference_mode()
    def predict(self, text):
        tokens = self.tokenizer(text, truncation=True, max_length=self.length, return_tensors='pt')
        cls = self.encoder(**tokens).last_hidden_state[:, 0]
        projected = F.normalize(F.normalize(cls) @ self.a.T)
        scores = (8 * projected @ self.w.T).softmax(-1)[0]
        return [{'label': self.labels[i], 'score': round(scores[i].item()*100, 2)}
                for i in scores.argsort(descending=True)[:3]]


class Handler(BaseHTTPRequestHandler):
    def reply(self, data, mime='application/json', status=200):
        if isinstance(data, dict):
            data = json.dumps(data).encode()
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Permissions-Policy', 'microphone=(self)')
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = self.path.split('?')[0]
        if url not in assets:
            return self.send_error(404)
        self.reply(*assets[url])

    def do_POST(self):
        if self.headers.get('Origin') not in (None, 'http://127.0.0.1:8765', 'http://localhost:8765'):
            return self.send_error(403)
        try:
            n = int(self.headers.get('Content-Length', 0))
            if not 0 < n <= 16*32000:
                raise ValueError
            mime = self.headers.get_content_type()
            if self.path == '/speech' and mime == 'application/octet-stream' and n % 2 == 0:
                text = engine.transcribe(self.rfile.read(n))
            elif self.path == '/predict' and mime == 'application/json' and n <= 4096:
                text = json.loads(self.rfile.read(n))
            else:
                raise ValueError
            if not isinstance(text, str) or not 0 < len(text.strip()) <= 300:
                raise ValueError
        except (TypeError, ValueError):
            return self.reply({'error': 'No clear request. Speak closer to the mic or type a short sentence.'}, status=400)
        with lock:
            results = route(text.strip(), engine.predict)
        self.reply({'text': text.strip(), 'results': results})


if __name__ == '__main__':
    import mimetypes
    dist = ROOT / 'dist'
    assets = {'/' + p.relative_to(dist).as_posix(): (p.read_bytes(), mimetypes.guess_type(p.name)[0] or 'application/octet-stream')
              for p in dist.rglob('*') if p.is_file()}
    if '/index.html' not in assets:
        raise SystemExit('Run npm ci and npm run build first.')
    assets['/'] = assets['/index.html']
    engine = Engine()
    print('Open http://127.0.0.1:8765', flush=True)
    ThreadingHTTPServer(('127.0.0.1', 8765), Handler).serve_forever()

