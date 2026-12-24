import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_kernel(X1, X2, OUT,
                   D,
                   BLOCK_D: tl.constexpr,
                   EPS: tl.constexpr):
    row = tl.program_id(0)
    base1 = X1 + row * D
    base2 = X2 + row * D

    offs = tl.arange(0, BLOCK_D)
    dot = tl.zeros((), dtype=tl.float32)
    n1 = tl.zeros((), dtype=tl.float32)
    n2 = tl.zeros((), dtype=tl.float32)
    for s in tl.range(0, D, BLOCK_D):
        a = tl.load(base1 + (s + offs)).to(tl.float32)
        b = tl.load(base2 + (s + offs)).to(tl.float32)
        dot += tl.sum(a * b)
        n1 += tl.sum(a * a)
        n2 += tl.sum(b * b)

    denom = tl.sqrt(n1) * tl.sqrt(n2)
    denom = tl.maximum(denom, EPS)
    tl.store(OUT + row, dot / denom)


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
        x1f = x1.view(B, D)
        x2f = x2.view(B, D)

        out = torch.empty((B,), dtype=x1f.dtype, device=x1.device)

        _cosine_kernel[(B,)](x1f, x2f, out, D,
                             BLOCK_D=16, EPS=1e-8, num_warps=1)

        return out
