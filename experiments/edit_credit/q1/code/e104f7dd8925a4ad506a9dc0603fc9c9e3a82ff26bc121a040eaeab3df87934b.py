import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _einsum_square_kernel(X, Out, K, BLOCK_K: tl.constexpr):
    row = tl.program_id(0)
    offs_k = tl.arange(0, BLOCK_K)
    mask = offs_k < K
    acc = tl.zeros((BLOCK_K,), dtype=X.dtype.element_ty)
    xptr = X + row * K + offs_k
    x = tl.load(xptr, mask=mask, other=0.0)
    acc += x
    s = tl.sum(acc)
    tl.store(Out + row, s * s)


class ModelNew(nn.Module):
    def __init__(self, input_size, reduction_indices):
        super().__init__()
        self.reduction_indices = reduction_indices

    def forward(self, x):
        out = torch.empty(x.shape[:2], device=x.device, dtype=x.dtype)
        I, J, K = x.shape
        BLOCK_K = triton.next_power_of_2(K)
        _einsum_square_kernel[(I * J,)](
            x, out, K, BLOCK_K=BLOCK_K
        )
        return out
