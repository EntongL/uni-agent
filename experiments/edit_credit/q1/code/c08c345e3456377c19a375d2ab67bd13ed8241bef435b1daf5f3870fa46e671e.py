import torch
import torch.nn as nn
import triton
import triton.language as tl


# Per-row top-K (descending) + ELU. One program per row.
# x: (R, C). out: (R, K). k = number of elements extracted from each sample's
# (row) dimension, matching the reference intent and framework shape R*K.
@triton.jit
def _row_topk_elu_kernel(x_ptr, out_ptr, C, K, R, B: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, B)
    mask = offs < C
    base = row * C
    x = tl.load(x_ptr + base + offs, mask=mask, other=float('-inf'))

    obase = row * K
    for i in tl.range(0, K):
        m = tl.max(x, 0)
        idx = tl.argmax(x, 0)
        mv = tl.where(m > 0, m, tl.exp(m) - 1)
        tl.store(out_ptr + obase + i, mv)
        x = tl.where(offs == idx, float('-inf'), x)


class ModelNew(nn.Module):
    def __init__(self, k: int):
        super().__init__()
        self.k = k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x expected 2-D (R, C); per-row topk over the last (sample) dimension.
        if x.dim() == 1:
            x2 = x.reshape(1, -1)
        else:
            x2 = x
        R = x2.shape[0]
        C = x2.shape[1]
        K = min(self.k, C)
        dev = x.device
        out = torch.empty((R, K), device=dev, dtype=x.dtype)
        B = triton.next_power_of_2(C)
        _row_topk_elu_kernel[(R,)](x2, out, C, K, R, B=B)
        return out


def get_inputs():
    x = torch.randn(64, 128)
    return [x]


def get_init_inputs():
    return [128]
