from PIL import Image
from omnisg.vision.vlm_images import enlarge_crop, fit_panel


def test_small_crop_enlarged_without_stretching():
    assert enlarge_crop(Image.new('RGB',(40,20))).size == (768,384)


def test_large_crop_not_reduced():
    assert enlarge_crop(Image.new('RGB',(1200,600))).size == (1200,600)


def test_fit_panel_enlarges_and_reduces():
    assert fit_panel(Image.new('RGB',(20,10)),480,280).size == (480,240)
    assert fit_panel(Image.new('RGB',(2000,1000)),480,280).size == (480,240)
