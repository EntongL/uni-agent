import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_pad1d_kernel(X, Y,
                       L,
                       BN: tl.constexpr):
    col0 = tl.program_id(0) * BN
    off = col0 + tl.arange(0, BN)
    r = tl.maximum(tl.load(X + off), 0.0)
    tl.store(Y + off + 2, r)

    r0 = tl.zeros((BN,), tl.float32)
    for e in tl.static_range(4):
        ee = e - 2
        tl.store(Y + ee + tl.arange(0, BN), r0)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.in_channels = in_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, L = x.shape
        out = torch.empty((B, C, L + 4), device=x.device, dtype=x.dtype)
        BN = 128
        _relu_pad1d_kernel[(1, triton.cdiv(L, BN))](x, out, L, BN=BN)
        return out
