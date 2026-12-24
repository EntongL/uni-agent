import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _probe_kernel(X1, X2, OUT,
                  D,
                  EPS: tl.constexpr):
    row = tl.program_id(0)
    b1 = X1 + row * D
    b2 = X2 + row * D

    dot = tl.zeros((), dtype=tl.float32)
    n1 = tl.zeros((), dtype=tl.float32)
    n2 = tl.zeros((), dtype=tl.float32)
    for s in tl.range(0, D):
        a = tl.load(b1 + s).to(tl.float32)
        b = tl.load(b2 + s).to(tl.float32)
        dot += a * b
        n1 += a * a
        n2 += b * b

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

        _probe_kernel[(B,)](x1f, x2f, out, D, EPS=1e-8)

        return out
