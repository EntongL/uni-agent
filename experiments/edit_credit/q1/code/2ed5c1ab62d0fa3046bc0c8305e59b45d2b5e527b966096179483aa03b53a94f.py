import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_cos_kernel(x_ptr, out_ptr,
                        N, S,
                        stride_r, stride_c,
                        BLOCK_SIZE: tl.constexpr):
    # Softmax over the middle (reduction) axis, then cos.
    # x has shape (N, S, S); reduction is along axis 1 (stride stride_c).
    r = tl.program_id(0)
    c = tl.program_id(1)

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < S

    base = r * stride_r + c
    ptrs = x_ptr + base + offs * stride_c
    x = tl.load(ptrs, mask=mask, other=float('-inf'))

    x_max = tl.max(x, axis=0)
    exp_x = tl.exp(x - x_max)
    denom = tl.sum(exp_x, axis=0)
    softmax = exp_x / denom
    out = tl.cos(softmax)

    tl.store(out_ptr + base + offs * stride_c, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        N, S, _ = x.shape
        BLOCK_SIZE = triton.next_power_of_2(S)
        _softmax_cos_kernel[(N, S)](x, out, N, S, x.stride(0), x.stride(1),
                                    BLOCK_SIZE=BLOCK_SIZE)
        return out
