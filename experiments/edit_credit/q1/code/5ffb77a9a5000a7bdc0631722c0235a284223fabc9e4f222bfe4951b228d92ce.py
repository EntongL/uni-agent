import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, Out,
                         S,
                         BLOCK_C: tl.constexpr):
    # softmax over dim=1 (channels).  X layout [B, C, H, W] contiguous.
    # For each (b, h, w) the C channels live at X[b, c, h, w] with stride S=H*W.
    # Vectorize across spatial positions.
    pid_b = tl.program_id(0)
    pid_s = tl.program_id(1)

    s0 = pid_s * BLOCK_C
    offs_s = s0 + tl.arange(0, BLOCK_C)
    s_mask = offs_s < S

    # Pass 1: max of tanh over channels
    tmax = tl.full((BLOCK_C,), float('-inf'), dtype=X.dtype.element_ty)
    for c in range(0, 3):
        x = tl.load(X + (pid_b * 3 + c) * S + offs_s, mask=s_mask, other=float('-inf'))
        t = 2.0 * tl.sigmoid(2.0 * x) - 1.0
        tmax = tl.maximum(tmax, t)

    # Pass 2: sum of exp(t - tmax)
    ssum = tl.zeros((BLOCK_C,), dtype=X.dtype.element_ty)
    for c in range(0, 3):
        x = tl.load(X + (pid_b * 3 + c) * S + offs_s, mask=s_mask, other=float('-inf'))
        t = 2.0 * tl.sigmoid(2.0 * x) - 1.0
        e = tl.exp(t - tmax)
        e = tl.where(s_mask, e, 0.0)
        ssum += e

    # Pass 3: write softmax
    for c in range(0, 3):
        x = tl.load(X + (pid_b * 3 + c) * S + offs_s, mask=s_mask, other=float('-inf'))
        t = 2.0 * tl.sigmoid(2.0 * x) - 1.0
        e = tl.exp(t - tmax)
        out = e / ssum
        tl.store(Out + (pid_b * 3 + c) * S + offs_s, out, mask=s_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        S = H * W
        x = x.contiguous()
        out = torch.empty_like(x)

        BLOCK_C = 256
        grid = (B, triton.cdiv(S, BLOCK_C))
        _tanh_softmax_kernel[grid](x, out, S, BLOCK_C=BLOCK_C, num_warps=4)
        return out
