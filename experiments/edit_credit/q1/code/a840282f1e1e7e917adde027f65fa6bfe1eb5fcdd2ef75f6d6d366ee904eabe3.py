import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _einsum_square_kernel(x_ptr, out_ptr, K, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    acc = tl.zeros((BLOCK_K,), dtype=x_ptr.dtype.element_ty)
    for off in tl.range(0, K, BLOCK_K):
        k = off + tl.arange(0, BLOCK_K)
        mask = k < K
        val = tl.load(x_ptr + pid * K + k, mask=mask, other=0.0)
        acc += val
    total = tl.sum(acc)
    out = total * total
    tl.store(out_ptr + pid, out)


class ModelNew(nn.Module):
    def __init__(self, input_size, reduction_indices):
        super().__init__()
        self.reduction_indices = reduction_indices

    def forward(self, x):
        I, J, K = x.shape
        out = torch.empty((I, J), device=x.device, dtype=x.dtype)
        out_flat = out.view(-1)
        N = I * J
        BLOCK_K = 128
        grid = (N,)
        _einsum_square_kernel[grid](x, out_flat, K, BLOCK_K=BLOCK_K)
        return out
