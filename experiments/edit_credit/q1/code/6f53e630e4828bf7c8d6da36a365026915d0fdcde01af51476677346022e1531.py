import torch
import torch.nn as nn
import triton
import triton.language as tl


# Per-row top-K (descending) + ELU. One Triton program per row.
# x: (R, C)  ->  out: (R, K), each row holds its K largest values in
# descending order with ELU applied elementwise.
@triton.jit
def _row_topk_elu_kernel(x_ptr, out_ptr, C, K, B: tl.constexpr):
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
        R, C = x.shape
        K = self.k
        dev = x.device
        out = torch.empty((R, K), device=dev, dtype=x.dtype)
        B = triton.next_power_of_2(C)
        _row_topk_elu_kernel[(R,)](x, out, C, K, B=B)
        return out


def get_inputs():
    x = torch.randn(64, 128)
    return [x]


def get_init_inputs():
    return [128]
