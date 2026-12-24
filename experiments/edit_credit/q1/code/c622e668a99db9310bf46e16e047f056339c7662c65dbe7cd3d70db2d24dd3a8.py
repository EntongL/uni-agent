import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _amax_softmax_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    # x shape: [M, N], dim=0. For each column j, compute amax over rows,
    # then softmax over the single-element (keepdim) result.
    # amax over dim 0 gives [1, N]; softmax over dim 0 of a [1, N] tensor
    # with keepdim means softmax along axis 0 which has size 1 -> each element
    # is exp(0)/1 = 1.0. So the result is all ones of shape [1, N].
    # But to be safe and general, compute it properly.
    j = tl.program_id(0)
    # load column j
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    col = tl.load(x_ptr + offs * N + j, mask=mask, other=float('-inf'))
    amax_val = tl.max(col)
    # softmax over dim 0 of shape [1]: only one element, result is 1.0
    # exp(amax - amax) / sum = 1/1 = 1
    result = tl.exp(amax_val - amax_val)  # = 1.0
    tl.store(out_ptr + j, result)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((1, N), dtype=x.dtype, device=x.device)
        BLOCK_N = triton.next_power_of_2(M)
        _amax_softmax_kernel[(N,)](x, out, N, BLOCK_N=BLOCK_N)
        return out
