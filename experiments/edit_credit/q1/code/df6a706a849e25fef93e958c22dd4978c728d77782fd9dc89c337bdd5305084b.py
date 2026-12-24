import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_abs_kernel(
    x_ptr, out_ptr,
    C,  # reduction dim size (channels)
    W,  # inner (h*w) elements per batch
    BLOCK_C: tl.constexpr,
):
    # Each program handles one (batch, spatial) position -> a vector of C channels.
    pid = tl.program_id(0)
    # x layout: [batch, C, W]; position p corresponds to batch b = p // W, w = p % W
    # For a given (b, w), the C channels are at x[b, c, w] = (b*C + c)*W + w
    base = x_ptr + pid  # x[b, 0, w]
    offs = tl.arange(0, BLOCK_C)
    mask = offs < C
    x = tl.load(base + offs * W, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    sum_exp = tl.sum(exp, axis=0)
    logsumexp = x_max + tl.log(sum_exp)
    out = tl.abs(logsumexp - x)
    tl.store(x_ptr + pid + offs * W, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        if x.dim() == 4:
            batch, c, h, w = x.shape
            W = h * w
            num_pos = batch * W
            BLOCK_C = triton.next_power_of_2(c)
            _logsoftmax_abs_kernel[(num_pos,)](
                x, out, c, W, BLOCK_C=BLOCK_C,
            )
        else:
            # fallback: 2D [batch, C]
            batch, c = x.shape
            BLOCK_C = triton.next_power_of_2(c)
            _logsoftmax_abs_kernel[(batch,)](
                x, out, c, 1, BLOCK_C=BLOCK_C,
            )
        return out
