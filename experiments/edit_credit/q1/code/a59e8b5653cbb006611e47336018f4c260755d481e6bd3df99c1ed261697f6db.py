import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _einsum_square_kernel(x_ptr, out_ptr, K, BLOCK_K: tl.constexpr):
    row = tl.program_id(0)
    offs_k = tl.arange(0, BLOCK_K)
    mask_k = offs_k < K
    acc = tl.zeros((BLOCK_K,), dtype=x_ptr.dtype.element_ty)
    for start in range(0, K, BLOCK_K):
        k = start + offs_k
        mask = k < K
        vals = tl.load(x_ptr + row * K + k, mask=mask, other=0.0)
        acc += vals
    total = tl.sum(acc)
    tl.store(out_ptr + row, total * total)


class ModelNew(nn.Module):
    def __init__(self, input_size, reduction_indices):
        super().__init__()
        self.reduction_indices = reduction_indices

    def forward(self, x):
        out = torch.empty(x.shape[0], x.shape[1], device=x.device, dtype=x.dtype)
        M = x.shape[0] * x.shape[1]
        K = x.shape[2]
        x2d = x.reshape(M, K)
        BLOCK_K = 256
        grid = (M,)
        _einsum_square_kernel[grid](
            x2d, out, K, BLOCK_K=BLOCK_K, num_warps=4
        )
        return out
