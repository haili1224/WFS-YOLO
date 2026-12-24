"""Offline structural checks. No datasets or checkpoints required."""

import torch
from wfs import MODELS, build
from wfs.superwave_mamba import SuperletDWT, SuperletIDWT

EXPECTED = {
    "v5s": 9126062,
    "p2": 10032376,
    "wfs": 18164806,
    "s": 13703452,
    "w": 11574177,
    "f": 13279609,
    "sw": 15081413,
    "sf": 16786845,
    "wf": 14657570,
    "w4": 18186671,
    "w8": 18251375,
    "w8_16": 18465304,
    "f16": 18772231,
    "se": 15212997,
    "eca": 15081418,
    "no_ssm": 16111686,
    "hf_only": 16111676,
    "spatial": 18164806,
}

if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.manual_seed(0)
    assert set(MODELS) == set(EXPECTED)
    x = torch.randn(1, 3, 7, 9)
    assert SuperletIDWT()(SuperletDWT()(x), x.shape[2:]).shape == x.shape
    for name, expected in EXPECTED.items():
        m = build(name).eval()
        count = sum(p.numel() for p in m.parameters())
        print(name, count, flush=True)
        assert count == expected, name
        assert m.stride.tolist() == ([8, 16, 32] if name == "v5s" else [4, 8, 16, 32])
        with torch.no_grad():
            result = m(torch.randn(1, 3, 96, 96))[0]
            assert (
                result.shape == (1, 14, 189 if name == "v5s" else 765) and torch.isfinite(result).all()
            )
        del m
    for classes, count in [(8, 18163518), (15, 18167130)]:
        assert sum(p.numel() for p in build(nc=classes).parameters()) == count
    model = build().train()
    loss = sum(v.square().mean() for v in model(torch.randn(2, 3, 96, 96)))
    loss.backward()
    assert torch.isfinite(loss)
    for idx in (8, 9, 11):
        assert any(
            p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0
            for p in model.model[idx].parameters()
        )
    print("All structure, shape and gradient checks passed.")
