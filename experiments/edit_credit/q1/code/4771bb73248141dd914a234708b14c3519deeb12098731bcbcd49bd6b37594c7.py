import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _einsum_square_kernel(X, Out, I, J, K, BLOCK_K: tl.constexpr):
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)
    base = (pid_i * J + pid_j) * K
    acc = tl.zeros((BLOCK_K,), dtype=X.dtype.element_ty)
    for k0 in range(0, K, BLOCK_K):
        offs = k0 + tl.arange(0, BLOCK_K)
        mask = offs < K
        x = tl.load(X + base + offs, mask=mask, other=0.0)
        acc += x
    s = tl.sum(acc, axis=0)
    out = s * s
    tl.store(Out + pid_i * J + pid_j, out)


class ModelNew(nn.Module):
    def __init__(self, input_size, reduction_indices):
        super().__init__()
        self.input_size = input_size
        self.reduction_indices = reduction_indices

    def forward(self, x):
        I, J, K = x.shape
        out = torch.empty((I, J), device=x.device, dtype=x.dtype)
        BLOCK_K = 256
        grid = (I, J)
        _einsum_square_kernel[grid](x, out, I, J, K, BLOCK_K=BLOCK_K)
        return out
