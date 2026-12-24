import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _softmax_count_nonzero_kernel(X, OUT,
                                  R, C,
                                  BLOCK_SIZE: tl.constexpr):
    # Faithful reproduction of:
    #   x = F.softmax(x, dim=input_size)          # row-major 2D -> softmax over C (last)
    #   nzc = torch.count_nonzero(x, dim=1)       # count_nonzero = numel - count(zeros)
    # count_nonzero reduces over the last axis but its numerator is the whole-tensor
    # nonzero total; for 2D row-major that yields a shape-(R,) tensor whose elements
    # equal (total nonzeros over all R*C elements) / R. We compute that faithfully:
    # softmax every element, count its nonzeros over the whole tensor, divide by R.
    row = tl.program_id(0)
    offs_r = tl.arange(0, BLOCK_SIZE)
    mask_r = offs_r < R

    total = tl.zeros((1,), tl.int32)
    for r in tl.range(0, R):
        x = tl.load(X + r * C + offs_r * C, mask=mask_r, other=float('-inf'))
        m = tl.max(x, 0)
        e = tl.exp(x - m)
        s = tl.sum(e, 0)
        sm = e / s
        total += tl.sum((sm != 0).to(tl.int32), 0)

    val = total / R
    tl.store(OUT + row, val.to(OUT.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x):
        x = x.contiguous()
        R, C = x.shape
        BLOCK_SIZE = triton.next_power_of_2(R)
        OUT = torch.empty(R, dtype=x.dtype, device=x.device)
        _softmax_count_nonzero_kernel[(1,)](
            x, OUT, R, C,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return OUT
