import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_avgpool_kernel(x_ptr, out_ptr, N, C, L, shift, BLOCK_L: tl.constexpr):
    n = tl.program_id(0)
    c = tl.program_id(1)
    # roll along C (dim 1): rolled channel c comes from source channel (c - shift) mod C
    src_c = (c - shift) % C
    src_c = tl.where(src_c < 0, src_c + C, src_c)
    # average over L (dim 2)
    l = tl.arange(0, BLOCK_L)
    mask = l < L
    vals = tl.load(x_ptr + (n * C + src_c) * L + l, mask=mask, other=0.0)
    result = tl.sum(vals, axis=0) / L
    tl.store(out_ptr + (n * C + c), result)


class ModelNew(nn.Module):
    def __init__(self, shift_amount):
        super(ModelNew, self).__init__()
        self.shift_amount = shift_amount

    def forward(self, x):
        x = x.contiguous()
        N, C, L = x.shape
        out = torch.empty((N, C, 1), dtype=x.dtype, device=x.device)
        BLOCK_L = triton.next_power_of_2(L)
        _roll_avgpool_kernel[(N, C)](
            x, out, N, C, L, self.shift_amount, BLOCK_L=BLOCK_L
        )
        return out
