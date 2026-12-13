import json
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest
from PIL import Image

REFERENCE_DIR = Path(__file__).resolve().parents[1] / "references" / "detection"


def _load_reference_module(name):
    spec = spec_from_file_location(name, REFERENCE_DIR / f"{name}.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def coco_utils(monkeypatch):
    pytest.importorskip("pycocotools")
    # The scripts import their sibling transforms module as a top-level name.
    monkeypatch.setitem(sys.modules, "transforms", _load_reference_module("transforms"))
    return _load_reference_module("coco_utils")


@pytest.fixture
def annotation():
    return {
        "id": 1,
        "image_id": 1,
        "bbox": [0, 0, 2, 2],
        "category_id": 1,
        "iscrowd": 0,
        "area": 4,
    }


def test_convert_coco_polys_to_mask_decodes_masks_by_default(coco_utils, annotation):
    annotation["segmentation"] = [[0, 0, 2, 0, 2, 2, 0, 2]]
    _, target = coco_utils.ConvertCocoPolysToMask()(
        Image.new("RGB", (4, 4)), {"image_id": 1, "annotations": [annotation]}
    )
    assert target["masks"].shape == (1, 4, 4)
    assert target["masks"].sum().item() == 4


@pytest.mark.parametrize("with_masks", [False, True])
def test_get_coco_v1_forwards_mask_request(coco_utils, annotation, tmp_path, with_masks):
    (tmp_path / "val2017").mkdir()
    Image.new("RGB", (4, 4)).save(tmp_path / "val2017" / "image.png")
    (tmp_path / "annotations").mkdir()
    if with_masks:
        annotation["segmentation"] = [[0, 0, 2, 0, 2, 2, 0, 2]]
    data = {
        "images": [{"id": 1, "file_name": "image.png", "width": 4, "height": 4}],
        "annotations": [annotation],
        "categories": [{"id": 1, "name": "object"}],
    }
    (tmp_path / "annotations" / "instances_val2017.json").write_text(json.dumps(data))
    _, target = coco_utils.get_coco(tmp_path, "val", transforms=None, with_masks=with_masks)[0]
    assert target["boxes"].tolist() == [[0, 0, 2, 2]]
    assert target["labels"].tolist() == [1]
    assert ("masks" in target) == with_masks
    if with_masks:
        assert target["masks"].sum().item() == 4
