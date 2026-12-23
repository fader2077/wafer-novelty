import numpy as np
import pytest
import torch

pytest.importorskip("onnx")
from src.deploy import export, infer_onnx, small_gallery  # noqa: E402
from src.run import Net, infer  # noqa: E402


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_exported_models_match_the_network(tmp_path):
    torch.manual_seed(0)
    x = torch.randint(0, 3, (128, 64, 64), dtype=torch.uint8).cuda()
    net = Net(8).cuda().eval()
    want = infer(net, x)
    fp32, int8 = export(net, x, tmp_path)
    for a, b in zip(want, infer_onnx(fp32, x)):
        assert torch.allclose(a, b, atol=1e-3)
    assert torch.nn.functional.cosine_similarity(want[1], infer_onnx(int8, x)[1]).min() > 0.95
    assert int8.stat().st_size < 0.35 * fp32.stat().st_size


def test_small_gallery_is_balanced_and_takes_all_of_a_rare_class():
    y = np.r_[np.zeros(5000), np.ones(900), np.full(30, 2)].astype(int)
    pick = small_gallery(y, np.random.default_rng(0), 300)
    assert np.bincount(y[pick]).tolist() == [100, 100, 30] and len(set(pick)) == 230
