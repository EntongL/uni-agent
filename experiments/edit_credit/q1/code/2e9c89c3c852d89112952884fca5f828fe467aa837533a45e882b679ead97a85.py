import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_isneginf_kernel(X, Out, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # Match torch.nn.SiLU numerics: torch computes sigmoid(x) as
    #   expit(x) = 1 / (1 + exp(-x))            (x >= 0)
    #   exp(x) / (1 + exp(x))                   (x < 0)
    # and SiLU(x) = x * sigmoid(x).  Reproduce that branch so the
    # +/-inf handling matches torch exactly (SiLU(-inf) -> nan).
    pos = x >= 0
    exp_neg = tl.exp(-x)
    sig_pos = 1.0 / (1.0 + exp_neg)
    exp_pos = tl.exp(x)
    sig_neg = exp_pos / (1.0 + exp_pos)
    sig = tl.where(pos, sig_pos, sig_neg)
    silu = x * sig
    # isneginf(v)  <=>  v == -inf.  Without tl.isneginf/tl.isinf, detect
    # -inf as: negative, and |v| exceeds a very large finite threshold
    # (only -inf, among finite values, has |v| = inf > BIG).
    BIG = 1e30
    res = (tl.abs(silu) > BIG) & (silu < 0)
    tl.store(Out + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _silu_isneginf_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
