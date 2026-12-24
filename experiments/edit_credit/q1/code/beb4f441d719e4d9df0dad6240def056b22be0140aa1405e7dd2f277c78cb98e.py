import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_cosine_kernel(x1_ptr, x2_ptr, out_ptr,
                           M, N, eps,
                           BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base1 = x1_ptr + pid * N
    base2 = x2_ptr + pid * N

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    dot = 0.0
    n1 = 0.0
    n2 = 0.0
    for start in range(0, N, BLOCK_SIZE):
        cur = start + offs
        m = cur < N
        a = tl.load(base1 + cur, mask=m, other=0.0)
        b = tl.load(base2 + cur, mask=m, other=0.0)
        dot += tl.sum(a * b)
        n1 += tl.sum(a * a)
        n2 += tl.sum(b * b)

    denom = tl.sqrt(n1) * tl.sqrt(n2)
    val = dot / (denom + eps)
    tl.store(out_ptr + pid, val)


class ModelNew(nn.Module):
    def __init__(self, flatten_start_dim, flatten_end_dim):
        super().__init__()
        self.flatten_start_dim = flatten_start_dim
        self.flatten_end_dim = flatten_end_dim
        self.eps = 1e-8

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        orig_shape = x1.shape
        M = orig_shape[0]
        N = 1
        for i in range(1, len(orig_shape)):
            N *= orig_shape[i]
        out = torch.empty((M,), dtype=x1.dtype, device=x1.device)
        BLOCK_SIZE = 1024
        grid = (M,)
        _flatten_cosine_kernel[grid](x1, x2, out, M, N, self.eps, BLOCK_SIZE=BLOCK_SIZE)
        return out
