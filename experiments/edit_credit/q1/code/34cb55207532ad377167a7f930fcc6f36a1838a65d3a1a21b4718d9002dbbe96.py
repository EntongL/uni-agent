import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_dim1_kernel(
    x_ptr,
    scalar_ptr,
    out_ptr,
    B,
    S,
    W,
    BL: tl.constexpr,
    BC: tl.constexpr,
    NC: tl.constexpr,
    FP2: tl.constexpr,
    FS: tl.constexpr,
    invF: tl.constexpr,
):
    b = tl.program_id(0)
    row = tl.program_id(1)
    row0 = row * BL
    row_mask = (row0 + tl.arange(0, BL)) < S

    rbase = b * S * S + (row0 + tl.arange(0, BL)) * S
    cols = tl.arange(0, BC)
    acc = tl.zeros((BL, BC), dtype=x_ptr.dtype.element_ty)
    for c in tl.static_range(NC):
        cc = c * BC
        for f in tl.static_range(FS):
            ptr = x_ptr + (f * S * S) + (rbase + cc)[:, None] + cols[None, :]
            acc += tl.load(ptr)

    out = acc * invF * tl.load(scalar_ptr)
    ooff = (b * S + row0 + tl.arange(0, BL))[:, None] * W + tl.arange(0, BC)[None, :]
    omask = row_mask[:, None]
    tl.store(out_ptr + ooff, out, mask=omask)


class ModelNew(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.num_features = int(num_features)
        self.scalar_tensor = torch.scalar_tensor(1.0)

    def forward(self, x):
        B, F, S, W = x.shape
        self.scalar_tensor = self.scalar_tensor.to(device=x.device, dtype=x.dtype)
        out = torch.empty((B, 1, S, W), device=x.device, dtype=x.dtype)

        BL = 32
        BC = min(W, 64)
        BC = max(1, triton.next_power_of_2(BC))
        NC = triton.cdiv(W, BC)
        FS = max(1, triton.next_power_of_2(int(F)))
        FP2 = triton.next_power_of_2(int(F))
        invF = (1.0 / float(F))
        grid = (B, triton.cdiv(S, BL))
        _mean_dim1_kernel[grid](
            x, self.scalar_tensor, out,
            B, S, W,
            BL=BL, BC=BC, NC=NC, FP2=FP2, FS=FS, invF=invF,
        )
        return out


if __name__ == "__main__":
    _ref = __import__("reference").Model(3)
    _x = torch.randn(16, 3, 256, 256)
    _r = _ref(_x)
    _m = ModelNew(3)
    _n = _m(_x)
    _err = (_r - _n).abs().max().item()
    print("max_abs_diff", _err)
    print("shape", tuple(_n.shape), "ref", tuple(_r.shape))
