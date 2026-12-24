import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _onehot_linear_relu(x_ptr, W_ptr, b_ptr, out_ptr,
                        C, D,
                        BLK: tl.constexpr):
    # out[b,d] = relu( W[d, x[b]] + b[d] ),  x[b] in [0, C).
    # The one-hot index x[b] is gathered per column; the gather value is a
    # scalar (no 2D tl.dot needed, so it works for any C).
    pid = tl.program_id(0)
    b = pid // D
    d0 = (pid % D) * BLK
    dd = d0 + tl.arange(0, BLK)
    idx = tl.load(x_ptr + b)              # scalar int64
    idx = idx.to(tl.int32)
    Wrow = W_ptr + idx * D + d0           # [D, C] viewed row-major
    w = tl.load(Wrow + dd * C)            # (BLK,) f32
    bias = tl.load(b_ptr + d0)            # (BLK,) f32
    acc = w + bias
    acc = tl.maximum(acc, 0.0)
    tl.store(out_ptr + b * D + dd, acc)


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.classes = int(classes)
        self.embedding_dim = int(embedding_dim)
        # Keep the reference Linear/ReLU so weight/bias params are initialized
        # and captured by the harness exactly like the reference Model.
        self.seq = nn.Sequential(nn.Linear(classes, embedding_dim), nn.ReLU())

    def forward(self, x):
        C = self.classes
        D = self.embedding_dim
        BLK = 64
        x = x.reshape(-1)
        N = x.numel()
        dev = x.device
        x64 = x.to(torch.int64)
        W = self.seq[0].weight.detach()   # [D, C] f32
        b = self.seq[0].bias.detach()     # [D] f32
        out = torch.empty((N, D), dtype=torch.float32, device=dev)
        nblk = (D + BLK - 1) // BLK
        grid = (N * nblk,)
        _onehot_linear_relu[grid](x64, W, b, out, C, D, BLK=BLK)
        return out
