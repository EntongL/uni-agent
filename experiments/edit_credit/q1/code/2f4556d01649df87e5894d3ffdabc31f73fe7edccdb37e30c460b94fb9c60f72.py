import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_einsum_relu_kernel(
    x1_ptr, w1_ptr, b1_ptr, K1,
    x2_ptr, w2_ptr, b2_ptr, K2,
    out_ptr,
    OF, NI, NJ,
    BI: tl.constexpr, BJ: tl.constexpr, BC: tl.constexpr,
):
    b = tl.program_id(0)
    ii = tl.program_id(1)
    jj = tl.program_id(2)
    bi = ii * BI + tl.arange(0, BI)
    bj = jj * BJ + tl.arange(0, BJ)
    offbc = tl.arange(0, BC)

    x1_row = x1_ptr + b * K1
    y1v = tl.zeros((BI,), dtype=x1_ptr.dtype.element_ty)
    for kc in range(0, K1, BC):
        xv = tl.load(x1_row + kc + offbc)  # [BC]
        wv = tl.load(w1_ptr + bi[:, None] * K1 + (kc + offbc)[None, :])  # [BI, BC]
        y1v += tl.sum(xv[None, :] * wv, 1)
    y1v += tl.load(b1_ptr + bi)

    x2_row = x2_ptr + b * K2
    y2v = tl.zeros((BJ,), dtype=x2_ptr.dtype.element_ty)
    for kc in range(0, K2, BC):
        xv2 = tl.load(x2_row + kc + offbc)  # [BC]
        wv2 = tl.load(w2_ptr + bj[:, None] * K2 + (kc + offbc)[None, :])  # [BJ, BC]
        y2v += tl.sum(xv2[None, :] * wv2, 1)
    y2v += tl.load(b2_ptr + bj)

    tile = tl.maximum(y1v[:, None] * y2v[None, :], 0.0)
    out_ptrs = out_ptr + b * (OF * OF) + bi[:, None] * OF + bj[None, :]
    tl.store(out_ptrs, tile)


class ModelNew(nn.Module):
    def __init__(self, einsum_equation, in_features1, in_features2, out_features):
        super().__init__()
        self.conv1 = nn.Linear(in_features1, out_features)
        self.conv2 = nn.Linear(in_features2, out_features)
        self.relu = nn.ReLU()
        self._of = out_features

    def forward(self, x1, x2):
        B1, K1 = x1.shape
        B2, K2 = x2.shape
        OF = self._of
        dev = x1.device
        w1, b1 = self.conv1.weight, self.conv1.bias
        w2, b2 = self.conv2.weight, self.conv2.bias

        out = torch.empty((B1, OF, OF), device=dev, dtype=x1.dtype)
        BI, BJ, BC = 64, 64, 64
        NI = OF // BI
        NJ = OF // BJ
        grid = (B1, NI, NJ)
        _fused_einsum_relu_kernel[grid](
            x1, w1, b1, K1,
            x2, w2, b2, K2,
            out,
            OF, NI, NJ,
            BI=BI, BJ=BJ, BC=BC,
        )
        return out
