import base64,hashlib,json,os,zipfile,urllib.request
from pathlib import Path
import msgpack
import numpy as np

def get(url,path,digest):
    if not Path(path).exists():
        urllib.request.urlretrieve(url,path)
    with open(path,'rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=digest:
            raise RuntimeError('Invalid download '+path)

base='https://huggingface.co/princeton-nlp/sup-simcse-bert-base-uncased/resolve/main/'
get(base+'vocab.txt','vocab.txt','07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3')
get(base+'flax_model.msgpack','flax_model.msgpack','57a5581e573cf9a29f545d2617e93953f871a98afea19467d1d19dbb9255eed1')
get('https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip','vosk-model-small-en-us-0.15.zip','30f26242c4eb449f948e42cb302dd7a686cb29a3423a8367f99ff41780942498')
with zipfile.ZipFile('vosk-model-small-en-us-0.15.zip') as z:
    z.extractall()
counter=iter(range(1000))
def export(code,buf):
    shape,dtype,data=msgpack.unpackb(buf)
    path=f'layer{next(counter)}.npy'
    np.save(path,np.frombuffer(data,dtype=dtype).reshape(shape))
    return path
with open('flax_model.msgpack','rb') as f:
    model=msgpack.unpack(f,ext_hook=export)
json.dump(model,open('weights.json','w'))
from cryptography.fernet import Fernet
head=Fernet(os.environ['CHECKPOINT_KEY']).decrypt(Path('adapted.enc').read_bytes())
assert hashlib.sha256(head).hexdigest()=='bc9891f0dafab46d94688ca000a1961342ce71c0806a638928dbda19928b3d97'
Path('head.bin').write_bytes(head)
