from types import SimpleNamespace
import numpy as np
import pytest
from PIL import Image


def test_feature_cosine_text_cache_and_batches(tmp_path):
    import torch
    from omnisg.eval.node_consistency.encoder import SiglipEncoder
    class Processor:
        def __call__(self,images=None,text=None,**kwargs):
            if images is not None:
                return {'pixel_values':torch.tensor(np.asarray([np.asarray(im).mean((0,1))[:2] for im in images]),dtype=torch.float32)}
            return {'input_ids':torch.tensor([[1,0] if 'red' in t else [0,1] for t in text])}
    class Model:
        logit_scale=torch.tensor([np.log(2.)]);logit_bias=torch.tensor([-1.])
        def get_image_features(self,pixel_values):return SimpleNamespace(pooler_output=pixel_values)
        def get_text_features(self,input_ids):return SimpleNamespace(pooler_output=input_ids.float())
    encoder=SiglipEncoder.__new__(SiglipEncoder)
    encoder.torch=torch;encoder.device=torch.device('cpu');encoder.dtype=torch.float32
    encoder.batch_size=1;encoder.native_logits=True;encoder.model=Model();encoder.processor=Processor()
    encoder.text_cache={};encoder.image_cache={};encoder.seen_texts=set();encoder.seen_images=set()
    encoder.stats={k:0 for k in ['text_cache_hits','image_cache_hits','text_forward_batches','image_forward_batches','encoded_unique_texts','encoded_unique_images']}
    red=tmp_path/'red.png';green=tmp_path/'green.png'
    Image.new('RGB',(8,4),(255,0,0)).save(red);Image.new('RGB',(8,4),(0,255,0)).save(green)
    scores=encoder.score([red,green],['red','red'])
    assert scores[0]['cosine_similarity']==pytest.approx(1.)
    assert scores[1]['cosine_similarity']==pytest.approx(0.)
    assert scores[0]['native_logit']==pytest.approx(1.)
    assert encoder.stats['encoded_unique_texts']==1
    assert encoder.stats['encoded_unique_images']==2
    repeat=encoder.score([red,green],['red','red'])
    assert repeat==scores
    assert encoder.stats['encoded_unique_texts']==1 and encoder.stats['image_cache_hits']==2
    with pytest.raises(ValueError):encoder._features(torch.zeros((1,2)))


def test_persistent_embedding_cache(tmp_path):
    import torch
    from omnisg.eval.node_consistency.encoder import SiglipEncoder
    e=SiglipEncoder.__new__(SiglipEncoder);e.torch=torch
    e.embedding_cache_dir=tmp_path;e.metadata={'model':'test','revision':'fixed','dtype':'float32'}
    vector=torch.tensor([.6,.8])
    assert e._disk_embedding('text','a photo of snow') is None
    e._disk_embedding('text','a photo of snow',vector)
    assert torch.equal(e._disk_embedding('text','a photo of snow'),vector)
    e.metadata['revision']='other'
    assert e._disk_embedding('text','a photo of snow') is None
