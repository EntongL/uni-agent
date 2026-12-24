import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=float('-inf'))
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    out = e / tl.sum(e, axis=0)
    tl.store(out_ptr + row * N + cols, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        # softmax over dim=1 (channels)
        C = shape[1]
        rows = shape[0] * shape[2] * shape[3]
        x2d = x.reshape(rows, C)
        out = torch.empty_like(x2d)
        BLOCK = triton.next_power_of_2(C)
        _softmax_kernel[(rows,)](x2d, out, C, BLOCK=BLOCK)
        return out.reshape(shape)
