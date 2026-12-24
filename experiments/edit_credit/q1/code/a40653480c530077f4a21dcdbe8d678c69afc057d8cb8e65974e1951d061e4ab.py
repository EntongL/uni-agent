import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_softmax_kernel(x_ptr, out_ptr,
                           M, N,
                           clamp_val,
                           BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(base + offs, mask=mask, other=float('-inf'))
    x = tl.clamp(x, -clamp_val, clamp_val)

    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    denom = tl.sum(e, axis=0)
    y = e / denom

    out = out_ptr + row * N
    tl.store(out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_val, softmax_dim):
        super().__init__()
        self.clamp_val = clamp_val
        self.softmax_dim = softmax_dim

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)

        if x.dim() == 2:
            M, N = x.shape
        else:
            # generic: collapse to 2D with inner = product of dims from softmax_dim on
            M = int(torch.numel(x)) // int(torch.prod(x.shape[self.softmax_dim:]))
            N = int(torch.prod(x.shape[self.softmax_dim:]))

        BLOCK_SIZE = triton.next_power_of_2(N)
        _clamp_softmax_kernel[(M,)](
            x, out, M, N, self.clamp_val,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        if x.dim() == 2:
            return out
        return out.view(x.shape)
