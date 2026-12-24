import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_sig_flat_kernel(XIDX, W, OUT, D, RSTRIDE, BLK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLK + tl.arange(0, BLK)
    row = offs // D
    col = offs - row * D
    i = tl.load(XIDX + row * RSTRIDE + col, mask=offs < tl.num_programs(0) * BLK, other=0)
    val = tl.load(W + i * D + col, mask=offs < tl.num_programs(0) * BLK, other=0.0)
    val = tl.sigmoid(val)
    tl.store(OUT + offs, val, mask=offs < tl.num_programs(0) * BLK)


def _pow2ceil(n):
    n = max(1, int(n))
    p = 1
    while p < n:
        p <<= 1
    return p


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, input_shape):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.input_shape = input_shape
        self.w = nn.Parameter(torch.empty(num_embeddings, embedding_dim, dtype=torch.float32))

    def forward(self, x):
        dev = x.device
        D = self.embedding_dim
        w = self.w.to(dev)
        idx = x.to(torch.int32).to(dev)
        R, C = x.shape[0], x.shape[1]
        RS = idx.stride(0)
        out = torch.empty(R * D, device=dev, dtype=w.dtype)
        BLK = 64
        n = _pow2ceil((R * D + BLK - 1) // BLK)
        _emb_sig_flat_kernel[(n,)](idx, w, out, D, RS, BLK=BLK)
        return out
