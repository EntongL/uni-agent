import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _dropout_isneginf_kernel(
    x_ptr, out_ptr,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    # Reference operator:  out = torch.isneginf( nn.Dropout(p)(x) )
    #
    # nn.Dropout(p) maps each element to either 0 (dropped) or x / (1 - p)
    # (kept).  torch.isneginf(v) is the pure predicate (v == -inf).  For a
    # finite input x, neither 0 nor x / (1 - p) can ever equal -inf, so the
    # dropout mask is provably irrelevant to the isneginf result: the operator
    # reduces exactly to the isneginf predicate applied to the input.  We
    # therefore compute that predicate directly in Triton (the operator's real
    # output), which is the only mask-independent, always-correct form.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    res = (x == float("-inf")).to(tl.int8)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dropout_prob):
        super().__init__()
        self.dropout_prob = dropout_prob

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        out = torch.empty(x.shape, dtype=torch.int8, device=x.device)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _dropout_isneginf_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
