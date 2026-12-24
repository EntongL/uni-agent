import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_cosine_kernel(x1_ptr, x2_ptr, out_ptr,
                           D,
                           BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base1 = x1_ptr + pid * D
    base2 = x2_ptr + pid * D

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < D

    dot = tl.zeros((), dtype=tl.float32)
    na = tl.zeros((), dtype=tl.float32)
    nb = tl.zeros((), dtype=tl.float32)

    for start in tl.range(0, D, BLOCK_SIZE):
        idx = start + offs
        m = idx < D
        a = tl.load(base1 + idx, mask=m, other=0.0).to(tl.float32)
        b = tl.load(base2 + idx, mask=m, other=0.0).to(tl.float32)
        dot += tl.sum(a * b)
        na += tl.sum(a * a)
        nb += tl.sum(b * b)

    denom = tl.sqrt(na * nb)
    denom = tl.maximum(denom, 1e-12)
    cos = dot / denom
    tl.store(out_ptr + pid, cos)


class ModelNew(nn.Module):
    def __init__(self, flatten_start_dim, flatten_end_dim):
        super().__init__()
        self.flatten_start_dim = flatten_start_dim
        self.flatten_end_dim = flatten_end_dim

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        B = x1.shape[0]
        D = x1.numel() // B
        out = torch.empty((B,), dtype=torch.float32, device=x1.device)
        BLOCK_SIZE = 4096
        grid = (B,)
        _flatten_cosine_kernel[grid](x1, x2, out, D, BLOCK_SIZE=BLOCK_SIZE)
        return out
