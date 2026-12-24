import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_maxpool1d_kernel(
    X, OUT,
    S, C, L, OL,
    KS, STRIDE, PAD, DIL,
    BLOCK_L: tl.constexpr,
    BLOCK_KS: tl.constexpr,
):
    pid = tl.program_id(0)
    l = pid % OL
    tmp = pid // OL
    c = tmp % C
    b = tmp // C

    offs_l = l * STRIDE + tl.arange(0, BLOCK_L)
    kk = tl.arange(0, BLOCK_KS)
    # gather positions [BLOCK_L, BLOCK_KS]
    pos = (offs_l * DIL - PAD)[:, None] + kk[None, :] * DIL
    valid_k = kk[None, :] < KS
    valid = (pos >= 0) & (pos < S) & valid_k
    x = tl.sqrt(tl.load(X + b * (S * C) + c * S + pos, mask=valid, other=0.0))
    val = tl.max(x, axis=1)  # [BLOCK_L]
    tl.store(OUT + b * (C * OL) + c * OL + l, val)


def _maxpool1d_out_size(L, kernel_size, stride, padding, dilation):
    # ceil mode = False
    effective = dilation * (kernel_size - 1) + 1
    return (L + 2 * padding - effective) // stride + 1


class ModelNew(nn.Module):
    def __init__(self, kernel_size, stride, padding, dilation):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x):
        B, C, L = x.shape
        S = L
        OL = _maxpool1d_out_size(L, self.kernel_size, self.stride, self.padding, self.dilation)
        out = torch.empty((B, C, OL), dtype=x.dtype, device=x.device)
        BLOCK_L = 16
        KS = self.kernel_size
        BLOCK_KS = triton.next_power_of_2(KS)
        grid = (B * C * OL,)
        _sqrt_maxpool1d_kernel[grid](
            x, out,
            S, C, L, OL,
            KS, self.stride, self.padding, self.dilation,
            BLOCK_L=BLOCK_L,
            BLOCK_KS=BLOCK_KS,
        )
        return out
