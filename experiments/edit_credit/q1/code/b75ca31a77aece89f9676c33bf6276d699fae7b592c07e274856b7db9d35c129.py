import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_avgpool1d_kernel(x_ptr, out_ptr, S, O):
    pid = tl.program_id(0)
    row = pid // O
    col = pid % O

    # input columns: 2*col, 2*col+1
    offs_in = 2 * col + tl.arange(0, 2)
    base = row * S
    mask_in = offs_in < S

    xv = tl.load(x_ptr + base + offs_in, mask=mask_in, other=0.0)

    # mish: x * tanh(softplus(x)) = x * tanh(ln(1 + exp(x)))
    sp = tl.log(1.0 + tl.exp(xv))
    t = tl.math.tanh(sp)
    mh = xv * t

    # avg_pool1d kernel=2 stride=2 -> average the two loaded values
    res = tl.sum(mh, axis=0) * 0.5

    tl.store(out_ptr + row * O + col, res)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, S = x.shape
        O = S // 2
        out = torch.empty((B, O), device=x.device, dtype=x.dtype)

        _mish_avgpool1d_kernel[(B * O,)](x, out, S, O)
        return out
