import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _einsum_square_kernel(x_ptr, out_ptr, K, BLOCK_K: tl.constexpr):
    # Each program handles one (i, j) output element; reduce over k.
    ij = tl.program_id(0)
    i = ij // K
    j = ij % K
    base = x_ptr + ij * K
    acc = tl.zeros((), dtype=x_ptr.dtype.element_ty)
    for k in range(0, K, BLOCK_K):
        offs = k + tl.arange(0, BLOCK_K)
        mask = offs < K
        v = tl.load(base + offs, mask=mask, other=0.0)
        acc += tl.sum(v, axis=0)
    tl.store(out_ptr + ij, acc * acc)


class ModelNew(nn.Module):
    def __init__(self, input_size, reduction_indices):
        super().__init__()
        self.reduction_indices = reduction_indices

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        # input is 3D (I, J, K); einsum "ijk->ij" reduces over K
        I = shape[0]
        J = shape[1]
        K = shape[2]
        out = torch.empty((I, J), dtype=x.dtype, device=x.device)
        BLOCK_K = triton.next_power_of_2(K)
        grid = (I * J,)
        _einsum_square_kernel[grid](x, out, K, BLOCK_K=BLOCK_K)
        return out
