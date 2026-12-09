from PIL import Image

from omnisg.operators import image_node_first as op


def test_head_context_and_local_coordinate_mapping(tmp_path, monkeypatch):
    candidate = {'temp_id': 'eye1', 'name': 'eye1', 'raw_label': 'eye',
                 'referring_expression': 'left eye', 'attributes': []}
    head = {'temp_id': 'head1', 'raw_label': 'head'}
    box = [114, 48, 124, 58]
    key, crop = op._small_refinement_context(candidate, box,
        [(head, [97, 30, 150, 90])], 322, 500, {})
    assert key == ('parent', 'head1')
    image = tmp_path / 'image.png'
    Image.new('RGB', (322, 500), 'white').save(image)
    initial = {'eye1': {'bbox_xyxy': box}}
    local = op._small_refinement_images(str(image), [candidate], initial, crop,
        tmp_path / 'clean.png', tmp_path / 'marked.png', 1024)
    seen = {}

    class Client:
        def __init__(self, entry):
            pass

        def chat_json(self, system, prompt, images):
            seen['images'] = images
            seen['system'] = system
            return {'results': [{'temp_id': 'eye1', 'action': 'refine',
                'refined_bbox_1000': [500, 500, 750, 750],
                'issues': [], 'confidence': .9}]}

    monkeypatch.setattr(op, 'LLMClient', Client)
    result = op._refine_grounding_group(('g', [candidate], initial, {}, str(image),
        local['marked_image'], 322, 500, {}, local))[0]
    assert len(seen['images']) == 3
    assert 'relative to the entire context crop' in seen['system']
    assert result['valid'] and result['action'] == 'refine'
    assert result['refined_bbox_xyxy'] == [crop[0]+round((crop[2]-crop[0])*.5, 2),
        crop[1]+round((crop[3]-crop[1])*.5, 2),
        crop[0]+round((crop[2]-crop[0])*.75, 2),
        crop[1]+round((crop[3]-crop[1])*.75, 2)]


def test_missing_parent_uses_enlarged_bounded_context():
    candidate = {'temp_id': 'e', 'raw_label': 'eye'}
    key, crop = op._small_refinement_context(candidate, [2, 3, 8, 9], [], 100, 80, {})
    assert key == ('individual', 'e')
    assert crop == [0, 0, 100, 80]


def test_invalid_local_response_falls_back(tmp_path, monkeypatch):
    class Client:
        def __init__(self, entry):
            pass
        def chat_json(self, system, prompt, images):
            return {'results': [{'temp_id': 'e', 'action': 'refine',
                'refined_bbox_1000': [-1, 10, 300, 400], 'issues': [], 'confidence': .9}]}
    monkeypatch.setattr(op, 'LLMClient', Client)
    candidate = {'temp_id': 'e', 'name': 'eye', 'raw_label': 'eye',
                 'referring_expression': 'eye', 'attributes': []}
    local = {'crop_bbox_xyxy': [10, 20, 50, 60], 'clean_image': 'clean', 'marked_image': 'marked'}
    result = op._refine_grounding_group(('g', [candidate], {'e': {'bbox_xyxy': [20, 30, 25, 35]}},
        {}, 'image', 'marked', 100, 100, {}, local))[0]
    assert not result['valid'] and result['failure_reason'] == 'invalid_refined_bbox'


def test_ordinary_refinement_keeps_full_image_coordinates(tmp_path, monkeypatch):
    source = tmp_path / 'source.png'
    Image.new('RGB', (500, 331), 'white').save(source)
    candidate = {'temp_id': 'fan', 'name': 'fan', 'raw_label': 'fan',
                 'referring_expression': 'upper right fan', 'attributes': []}
    initial = {'fan': {'bbox_xyxy': [394, 46, 439, 96]}}
    evidence = tmp_path / 'evidence.png'
    ordinary = op._draw_grounding_refinement(str(source), [candidate], initial, evidence, .2)
    with Image.open(evidence) as marked:
        assert marked.size == (500, 331)
    with Image.open(ordinary['crop_image']) as crop:
        assert crop.size != (500, 331)
    seen = {}
    class Client:
        def __init__(self, entry):
            pass
        def chat_json(self, system, prompt, images):
            seen.update(system=system, prompt=prompt, images=images)
            return {'results': [{'temp_id': 'fan', 'action': 'refine',
                'refined_bbox_1000': [788, 150, 878, 290], 'issues': [], 'confidence': .9}]}
    monkeypatch.setattr(op, 'LLMClient', Client)
    result = op._refine_grounding_group(('g', [candidate], initial, {}, str(source),
        str(evidence), 500, 331, {}, None, ordinary))[0]
    assert len(seen['images']) == 3
    assert 'full_original_image' in seen['prompt']
    assert 'never to the crop image' in seen['system']
    assert result['refined_bbox_xyxy'] == [394.0, 49.65, 439.0, 95.99]
