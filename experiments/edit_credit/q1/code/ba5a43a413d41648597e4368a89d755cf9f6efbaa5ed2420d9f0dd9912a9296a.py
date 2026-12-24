import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---- one-hot builder (exact F.one_hot semantics, 0/1 floats) ----
@triton.jit
def _one_hot_row_kernel(x_ptr, out_ptr, C, BLOCK_C: tl.constexpr):
    n = tl.program_id(0)
    idx = tl.load(x_ptr + n).to(tl.int32)
    offs = tl.arange(0, BLOCK_C)
    v = tl.where(offs == idx, 1.0, 0.0)
    tl.store(out_ptr + n * C + offs, v)


# ---- one-hot GEMV + bias + ReLU (one-hot row selects exactly W[idx,:]) ----
# y[d] = relu( sum_c onehot[n,c] * W[c,d] + b[d] ).
# Accumulate with a single fixed-order FMA chain over c so the result matches
# the exact one-hot GEMV (the single nonzero term) with no summation-order drift.
@triton.jit
def _onehot_gemv_kernel(onehot_ptr, w_ptr, b_ptr, out_ptr,
                        N, C, D, BLOCK_D: tl.constexpr):
    n = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    s = tl.zeros((BLOCK_D,), tl.float32)
    for c in range(C):
        s += tl.load(onehot_ptr + n * C + c).to(tl.float32) * tl.load(w_ptr + c * D + offs)
    b = tl.load(b_ptr + offs)
    r = s + b
    r = tl.where(r > 0.0, r, tl.zeros((), tl.float32))
    tl.store(out_ptr + n * D + offs, r)


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.classes = int(classes)
        self.embedding_dim = int(embedding_dim)
        self.seq = nn.Sequential(nn.Linear(self.classes, self.embedding_dim), nn.ReLU())

    def forward(self, x):
        N = x.shape[0]
        C = self.classes
        D = self.embedding_dim
        dev = x.device
        x32 = x.to(torch.int32)
        onehot = torch.empty((N, C), dtype=torch.float32, device=dev)
        _one_hot_row_kernel[(N,)](x32, onehot, C, BLOCK_C=triton.next_power_of_2(C))
        out = torch.empty((N, D), dtype=torch.float32, device=dev)
        _onehot_gemv_kernel[(N,)](onehot, self.seq[0].weight, self.seq[0].bias, out,
                                  N, C, D, BLOCK_D=triton.next_power_of_2(D))
        return out
