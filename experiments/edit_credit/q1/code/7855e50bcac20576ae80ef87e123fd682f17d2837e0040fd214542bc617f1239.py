import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _one_hot_fused_kernel(
    idx_ptr, W_ptr, b_ptr, out_ptr,
    N, C, D,
    BLOCK_D: tl.constexpr,
):
    n = tl.program_id(0)
    idx = tl.load(idx_ptr + n)
    base = W_ptr + idx * D
    offs_d = tl.arange(0, BLOCK_D)
    W_col = tl.load(base + offs_d)
    b = tl.load(b_ptr + offs_d)
    y = W_col + b
    y = tl.maximum(y, 0.0)
    tl.store(out_ptr + n * D + offs_d, y)


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.classes = classes
        self.embedding_dim = embedding_dim
        self.W = nn.Parameter(torch.empty(classes, embedding_dim))
        self.b = nn.Parameter(torch.empty(embedding_dim))
        nn.init.kaiming_uniform_(self.W, a=5 ** 0.5)
        nn.init.uniform_(self.b, -1.0 / (embedding_dim ** 0.5), 1.0 / (embedding_dim ** 0.5))

    def forward(self, x):
        N = x.shape[0]
        C = self.classes
        D = self.embedding_dim
        out = torch.empty((N, D), dtype=torch.float32, device=x.device)
        BLOCK_D = triton.next_power_of_2(D)
        _one_hot_fused_kernel[(N,)](x, self.W, self.b, out, N, C, D, BLOCK_D=BLOCK_D)
        return out
