import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_row_kernel(x_ptr, out_ptr,
                         stride_xm, stride_xn,
                         stride_om, stride_on,
                         N,
                         BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    ptrs = x_ptr + row * stride_xm + offs * stride_xn
    x = tl.load(ptrs, mask=mask, other=float('-inf'))

    x_max = tl.max(x, axis=0)
    x_max = tl.where(x_max == float('-inf'), 0.0, x_max)
    e = tl.exp(x - x_max)
    s = tl.sum(e, axis=0)
    y = e / s

    optrs = out_ptr + row * stride_om + offs * stride_on
    tl.store(optrs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        dim = self.input_shape
        x = x.contiguous()
        out = torch.empty_like(x)
        ndim = x.dim()
        dim = dim % ndim

        if dim == ndim - 1:
            # last dim: grid over rows
            N = x.shape[-1]
            M = x.numel() // N
            grid = (M,)
            BLOCK = triton.next_power_of_2(N)
            _softmax_row_kernel[grid](x, out,
                                      x.stride(-2), x.stride(-1),
                                      out.stride(-2), out.stride(-1),
                                      N,
                                      BLOCK_SIZE=BLOCK)
        else:
            # reduce along an inner dim: transpose view so it is the last dim
            xt = x.transpose(dim, ndim - 1).contiguous()
            outt = out.transpose(dim, ndim - 1)
            N = x.shape[dim]
            M = outt.numel() // N
            grid = (M,)
            BLOCK = triton.next_power_of_2(N)
            _softmax_row_kernel[grid](xt, outt,
                                      xt.stride(-2), xt.stride(-1),
                                      outt.stride(-2), outt.stride(-1),
                                      N,
                                      BLOCK_SIZE=BLOCK)
        return out
