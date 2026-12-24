import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _one_hot_fused_kernel(idx_ptr, W_ptr, b_ptr, out_ptr, D, BLOCK_D: tl.constexpr):
    n = tl.program_id(0)
    idx = tl.load(idx_ptr + n).to(tl.int32)
    offs = tl.arange(0, BLOCK_D)
    w = tl.load(W_ptr + idx * D + offs)
    bv = tl.load(b_ptr + offs)
    tl.store(out_ptr + n * D + offs, tl.maximum(w + bv, 0.0))


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.classes = int(classes)
        self.embedding_dim = int(embedding_dim)
        self.seq = nn.Sequential(nn.Linear(classes, embedding_dim), nn.ReLU())

    def forward(self, x):
        N = x.shape[0]
        D = self.embedding_dim
        lin = self.seq[0]
        W = lin.weight
        b = lin.bias
        out = torch.empty((N, D), dtype=torch.float32, device=x.device)
        x64 = x.to(torch.int64)
        _one_hot_fused_kernel[(N,)](x64, W, b, out, D, BLOCK_D=triton.next_power_of_2(D))
        return out
