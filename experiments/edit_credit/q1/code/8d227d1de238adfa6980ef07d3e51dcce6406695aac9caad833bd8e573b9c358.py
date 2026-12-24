import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_log10_kernel(X, OUT, total_elems, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elems
    x = tl.load(X + offsets, mask=mask)
    # SiLU(x) = x * sigmoid(x) = x / (1 + exp(-x))
    sig = tl.sigmoid(x)
    silu = x * sig
    # log10(silu) = log(silu) / log(10)
    LOG10E: tl.constexpr = 1.4426950408889634  # 1/ln(10)
    res = tl.log(silu) * (1.0 / 2.302585092994046)
    tl.store(OUT + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        total_elems = x.numel()
        x_contig = x.contiguous()
        out_contig = out.view(-1)
        x_flat = x_contig.view(-1)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_elems, BLOCK_SIZE),)
        _silu_log10_kernel[grid](x_flat, out_contig, total_elems, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(x.shape)
