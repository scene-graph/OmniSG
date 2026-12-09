"""Pinned local SigLIP2 inference, paired cosine scores and embedding caches."""
from __future__ import annotations
import importlib.metadata
import os
import re
import time
import platform
from pathlib import Path
import numpy as np
from PIL import Image
from .io import digest

MODEL='google/siglip2-large-patch16-256'
REVISION='787800c8990e6f058423089178e718139608408c'
TEXT_TEMPLATE='a photo of {label}'

def label_prompt(label):
    # Preserve arbitrary predicted noun phrases, including plurals and mass nouns.
    # An article is optional in this caption template; never guess from a fixed vocabulary.
    return TEXT_TEMPLATE.format(label=' '.join(label.strip().split()))



class SiglipEncoder:
    def __init__(self,model=MODEL,revision=None,device='auto',dtype='auto',batch_size=8,
                 cache_dir=None,local_files_only=False,native_logits=False):
        if batch_size<1:raise ValueError('batch_size must be positive')
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
        import torch
        from transformers import AutoModel,AutoProcessor
        self.torch=torch;self.batch_size=batch_size;self.native_logits=native_logits
        local=Path(model).is_dir()
        revision=revision or (REVISION if model==MODEL else None)
        if not local and (not revision or not re.fullmatch('[a-fA-F0-9]{40}',revision)):
            raise ValueError('remote model requires a fixed 40-character commit revision')
        if device=='auto':device='cuda' if torch.cuda.is_available() else 'cpu'
        if device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable')
        self.device=torch.device(device)
        if dtype=='auto':dtype='float16' if self.device.type=='cuda' else 'float32'
        types={'float32':torch.float32,'float16':torch.float16,'bfloat16':torch.bfloat16}
        if dtype not in types:raise ValueError('unsupported dtype')
        if self.device.type=='cpu' and dtype!='float32':raise ValueError('CPU scoring uses float32')
        if self.device.type=='cuda' and dtype=='bfloat16' and not torch.cuda.is_bf16_supported():
            raise ValueError('requested BF16 is unsupported by this GPU')
        self.dtype=types[dtype]
        torch.manual_seed(42);torch.use_deterministic_algorithms(True)
        if self.device.type=='cuda':
            torch.cuda.manual_seed_all(42);torch.backends.cuda.matmul.allow_tf32=False
            torch.backends.cudnn.benchmark=False;torch.cuda.reset_peak_memory_stats(self.device)
        kwargs={'revision':revision,'local_files_only':local_files_only,'trust_remote_code':False}
        if cache_dir:kwargs['cache_dir']=cache_dir
        tick=time.monotonic()
        self.processor=AutoProcessor.from_pretrained(model,**kwargs)
        self.model=AutoModel.from_pretrained(model,dtype=self.dtype,attn_implementation='eager',**kwargs)
        self.model=self.model.to(self.device).eval()
        self.text_cache={};self.image_cache={}
        self.stats={'model_load_count':1,'text_forward_batches':0,'image_forward_batches':0,
            'text_cache_hits':0,'image_cache_hits':0,'encoded_unique_texts':0,'encoded_unique_images':0,
            'text_vectors_encoded':0,'image_vectors_encoded':0}
        self.seen_texts=set();self.seen_images=set()
        self.metadata={'model':model,'revision':revision,'resolved_commit':getattr(self.model.config,'_commit_hash',None),
            'model_class':type(self.model).__name__,'processor_class':type(self.processor).__name__,
            'image_processor_implementation':type(self.processor.image_processor).__module__,
            'device':str(self.device),'dtype':dtype,'batch_size':batch_size,'native_logits':native_logits,
            'cosine_computation_dtype':'float32','text_template':TEXT_TEMPLATE,
            'processor_configuration':self.processor.image_processor.to_dict(),
            'dependencies':{k:importlib.metadata.version(k) for k in ['torch','transformers','huggingface-hub','numpy','pillow','tokenizers','safetensors','torchvision']},
            'load_seconds':round(time.monotonic()-tick,4),'cache_dir':cache_dir or os.environ.get('HF_HUB_CACHE'),
            'deterministic_algorithms':True,'seed':42,'attn_implementation':'eager',
            'gpu_name':torch.cuda.get_device_name(self.device) if self.device.type=='cuda' else None,
            'python_version':platform.python_version(),'torch_cuda_version':torch.version.cuda}
        if native_logits:
            self.metadata['native_logit_computation']='FP32 normalized cosine * exp(model.logit_scale) + model.logit_bias; native scale, no sigmoid/softmax'
        if local:
            self.metadata['local_model_files']={p.name:digest(p) for p in Path(model).glob('*') if p.is_file() and p.suffix in ['.json','.safetensors','.model']}
        if self.device.type=='cuda':self.metadata['gpu_name']=torch.cuda.get_device_name(self.device)

    def _inputs(self,items):
        return {k:v.to(device=self.device,dtype=self.dtype if v.is_floating_point() else v.dtype)
                for k,v in items.items()}

    def _features(self,result):
        torch=self.torch
        if isinstance(result,torch.Tensor):features=result
        elif getattr(result,'pooler_output',None) is not None:features=result.pooler_output
        elif isinstance(result,tuple) and len(result)>1:features=result[1]
        else:raise TypeError('feature output has no pooled embeddings')
        features=features.float()
        if features.ndim!=2 or not torch.isfinite(features).all() or (features.norm(dim=-1)<=0).any():
            raise ValueError('invalid model embeddings')
        return torch.nn.functional.normalize(features,p=2,dim=-1).cpu()

    def _disk_embedding(self,kind,key,feature=None):
        root=getattr(self,'embedding_cache_dir',None)
        if root is None:return feature
        import hashlib
        identity=str({k:self.metadata.get(k) for k in ['model','revision','dtype','local_model_files','processor_configuration']})
        token=hashlib.sha256((identity+kind+str(key)).encode()).hexdigest()
        path=Path(root)/(token+'.npy');path.parent.mkdir(parents=True,exist_ok=True)
        if feature is not None:
            temporary=path.with_suffix('.tmp')
            with temporary.open('wb') as stream:np.save(stream,feature.numpy(),allow_pickle=False)
            os.replace(temporary,path)
            return feature
        if path.exists():
            value=np.load(path,allow_pickle=False)
            if value.ndim!=1 or not np.isfinite(value).all():raise ValueError('invalid persistent embedding')
            return self.torch.from_numpy(value.copy())
        return None

    def encode_texts(self,texts):
        unique=list(dict.fromkeys(texts))
        self.stats['text_cache_hits']+=len(texts)-sum(t not in self.text_cache for t in unique)
        for text in unique:
            if text not in self.text_cache:
                stored=self._disk_embedding('text',text)
                if stored is not None:self.text_cache[text]=stored
        missing=[t for t in unique if t not in self.text_cache]
        for offset in range(0,len(missing),self.batch_size):
            batch=missing[offset:offset+self.batch_size]
            # The official SigLIP tokenizer uses fixed-length padding.
            inputs=self.processor(text=batch,padding='max_length',truncation=True,return_tensors='pt')
            with self.torch.inference_mode():features=self._features(self.model.get_text_features(**self._inputs(inputs)))
            for text,feature in zip(batch,features):self.text_cache[text]=self._disk_embedding('text',text,feature)
            self.stats['text_forward_batches']+=1
            self.stats['text_vectors_encoded']=self.stats.get('text_vectors_encoded',0)+len(batch)
            self.seen_texts.update(batch);self.stats['encoded_unique_texts']=len(self.seen_texts)
        return self.torch.stack([self.text_cache[t] for t in texts])

    def encode_images(self,paths):
        keys=[digest(p) for p in paths];unique={}
        for key,path in zip(keys,paths):unique.setdefault(key,path)
        for key in unique:
            if key not in self.image_cache:
                stored=self._disk_embedding('image',key)
                if stored is not None:self.image_cache[key]=stored
        missing=[(k,p) for k,p in unique.items() if k not in self.image_cache]
        self.stats['image_cache_hits']+=len(paths)-len(missing)
        for offset in range(0,len(missing),self.batch_size):
            batch=missing[offset:offset+self.batch_size];images=[]
            for _,path in batch:
                with Image.open(path) as image:images.append(image.convert('RGB'))
            inputs=self.processor(images=images,return_tensors='pt')
            with self.torch.inference_mode():features=self._features(self.model.get_image_features(**self._inputs(inputs)))
            for (key,_),feature in zip(batch,features):self.image_cache[key]=self._disk_embedding('image',key,feature)
            self.stats['image_forward_batches']+=1
            self.stats['image_vectors_encoded']=self.stats.get('image_vectors_encoded',0)+len(batch)
            self.seen_images.update(key for key,_ in batch);self.stats['encoded_unique_images']=len(self.seen_images)
        return self.torch.stack([self.image_cache[k] for k in keys])

    def score(self,paths,texts):
        if len(paths)!=len(texts):raise ValueError('one label prompt is required per image')
        if not paths:return []
        images=self.encode_images(paths);texts=self.encode_texts(texts)
        cosine=(images*texts).sum(dim=-1).clamp(-1,1).numpy().astype(np.float64)
        result=[{'cosine_similarity':float(v)} for v in cosine]
        if self.native_logits:
            if not hasattr(self.model,'logit_scale') or not hasattr(self.model,'logit_bias'):
                raise ValueError('model has no native SigLIP logit scale/bias')
            scale=float(self.model.logit_scale.detach().float().exp().cpu().reshape(-1)[0])
            bias=float(self.model.logit_bias.detach().float().cpu().reshape(-1)[0])
            for row in result:row['native_logit']=row['cosine_similarity']*scale+bias
        return result

    def runtime_report(self):
        if self.device.type=='cuda':self.torch.cuda.synchronize(self.device)
        return {**self.metadata,'cache_statistics':dict(self.stats),
            'cuda_peak_allocated_bytes':self.torch.cuda.max_memory_allocated(self.device) if self.device.type=='cuda' else None,
            'cuda_peak_reserved_bytes':self.torch.cuda.max_memory_reserved(self.device) if self.device.type=='cuda' else None}
