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
        a0 = tl.load(base1 + s).to(tl.float32)
        b0 = tl.load(base2 + s).to(tl.float32)
        a1 = tl.load(base1 + s + 1).to(tl.float32)
        b1 = tl.load(base2 + s + 1).to(tl.float32)
        a2 = tl.load(base1 + s + 2).to(tl.float32)
        b2 = tl.load(base2 + s + 2).to(tl.float32)
        a3 = tl.load(base1 + s + 3).to(tl.float32)
        b3 = tl.load(base2 + s + 3).to(tl.float32)
        a4 = tl.load(base1 + s + 4).to(tl.float32)
        b4 = tl.load(base2 + s + 4).to(tl.float32)
        a5 = tl.load(base1 + s + 5).to(tl.float32)
        b5 = tl.load(base2 + s + 5).to(tl.float32)
        a6 = tl.load(base1 + s + 6).to(tl.float32)
        b6 = tl.load(base2 + s + 6).to(tl.float32)
        a7 = tl.load(base1 + s + 7).to(tl.float32)
        b7 = tl.load(base2 + s + 7).to(tl.float32)
        a8 = tl.load(base1 + s + 8).to(tl.float32)
        b8 = tl.load(base2 + s + 8).to(tl.float32)
        a9 = tl.load(base1 + s + 9).to(tl.float32)
        b9 = tl.load(base2 + s + 9).to(tl.float32)
        a10 = tl.load(base1 + s + 10).to(tl.float32)
        b10 = tl.load(base2 + s + 10).to(tl.float32)
        a11 = tl.load(base1 + s + 11).to(tl.float32)
        b11 = tl.load(base2 + s + 11).to(tl.float32)
        a12 = tl.load(base1 + s + 12).to(tl.float32)
        b12 = tl.load(base2 + s + 12).to(tl.float32)
        a13 = tl.load(base1 + s + 13).to(tl.float32)
        b13 = tl.load(base2 + s + 13).to(tl.float32)
        a14 = tl.load(base1 + s + 14).to(tl.float32)
        b14 = tl.load(base2 + s + 14).to(tl.float32)
        a15 = tl.load(base1 + s + 15).to(tl.float32)
        b15 = tl.load(base2 + s + 15).to(tl.float32)
        a = tl.cat(tl.expand_dims(tl.cat(tl.expand_dims(tl.cat(tl.expand_dims(tl.cat(tl.expand_dims(tl.cat(tl.expand_dims(tl.cat(tl.expand_dims(tl.cat(tl.expand_dims(tl.cat(tl.expand_dims(tl.cat(tl.expand_dims(tl.cat(tl.expand_dims(tl.cat(tl.expand_dims(tl.cat(tl.expand_dims(tl.cat(tl.expand_dims(tl.cat(tl.expand_dims(tl.cat(tl.expand_dims(tl.cat(tl.expand_dims(a0), 0), a1), 0), a2), 0), a3), 0), a4), 0), a5), 0), a6), 0), a7), 0), a8), 0), a9), 0), a10), 0), a11), 0), a12), 0), a13), 0), a14), 0), a15), 0)
        b = tl.cat(tl.expand_dims(tl.cat(tl.expand_dims(tl.cat(tl.expand_dims(tl.cat(tl.expand_dims(tl.cat(tl.expand_dims(tl.cat(tl.expand_dims(tl.cat(tl.expand_dims(tl.cat(tl.expand_dims(tl.cat(tl.expand_dims(tl.cat(tl.expand_dims(tl.cat(tl.expand_dims(tl.cat(tl.expand_dims(tl.cat(tl.expand_dims(tl.cat(tl.expand_dims(tl.cat(tl.expand_dims(tl.cat(tl.expand_dims(b0), 0), b1), 0), b2), 0), b3), 0), b4), 0), b5), 0), b6), 0), b7), 0), b8), 0), b9), 0), b10), 0), b11), 0), b12), 0), b13), 0), b14), 0), b15), 0)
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

        BLOCK_D = 16
        _cosine_kernel[(B,)](x1f, x2f, out, D,
                             BLOCK_D=BLOCK_D, EPS=1e-8)

        return out
