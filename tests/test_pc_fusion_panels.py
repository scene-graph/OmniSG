import numpy as np
import pytest
from PIL import Image
from omnisg.operators.pc_node_first import _crop_for_panel, _verification_sheet


def test_box_and_mask_have_identical_crop_and_preserve_unmasked_pixels(tmp_path):
    image = tmp_path/'rgb.png'
    mask_path = tmp_path/'mask.png'
    Image.new('RGB', (160, 160), (80, 80, 80)).save(image)
    mask = np.zeros((160,160), dtype=np.uint8)
    mask[70:100,70:100] = 255
    Image.fromarray(mask).save(mask_path)
    c = {'view_path':str(image), 'mask_path':str(mask_path),
         'bbox_xyxy':[40,40,120,120], 'view':'v0', 'label':'box'}
    plain = _crop_for_panel(c, .2)
    overlay = _crop_for_panel(c, .2, with_mask=True)
    assert plain.size == overlay.size
    a,b = np.asarray(plain), np.asarray(overlay)
    # crop begins at (24,24); source (80,80) lies within the mask.
    assert not np.array_equal(a[56,56],b[56,56])
    assert np.array_equal(a[80,20],b[80,20])
    path = tmp_path/'sheet.jpg'
    _verification_sheet([{'pair_id':'p0','a':c,'b':c}],path,.2)
    with Image.open(path) as sheet:
        assert sheet.size == (2000,330)


def test_missing_mask_is_explicit(tmp_path):
    image = tmp_path/'rgb.png'
    Image.new('RGB',(100,100)).save(image)
    c={'view_path':str(image),'bbox_xyxy':[10,10,90,90],'view':'v','label':'x'}
    with pytest.raises(ValueError,match='saved SAM3 mask'):
        _crop_for_panel(c,.2,with_mask=True)


def test_tiny_object_is_enlarged_and_not_hidden_by_caption(tmp_path):
    image = tmp_path/'tiny.png'
    mask = tmp_path/'tiny_mask.png'
    Image.new('RGB', (40,40), (20,180,20)).save(image)
    Image.new('L', (40,40), 255).save(mask)
    c = {'view_path': str(image), 'mask_path': str(mask),
         'bbox_xyxy':[10,10,20,20], 'view':'overview_0', 'label':'tiny'}
    path = tmp_path/'sheet.png'
    _verification_sheet([{'pair_id':'p','a':c,'b':c}],path,.2)
    pixels = np.asarray(Image.open(path))
    # The object must occupy the panel centre rather than a tiny caption.
    assert pixels[180,250,1] > 100
    assert pixels[180,250,1] > pixels[180,250,0]
