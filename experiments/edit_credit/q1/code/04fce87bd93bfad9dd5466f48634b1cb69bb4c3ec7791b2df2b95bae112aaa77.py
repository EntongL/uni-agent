import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_abs_kernel(
    X,
    Out,
    dim_size,
    outer_size,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    # Each program handles one row of the reduction dimension.
    offs = tl.arange(0, BLOCK)
    mask = offs < dim_size
    row = X + pid * dim_size
    x = tl.load(row + offs, mask=mask, other=float("-inf"))
    x_max = tl.max(x, axis=0)
    # exp(x - max); masked lanes contribute 0
    e = tl.exp(x - x_max)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, axis=0)
    log_s = tl.log(s)
    out = x - x_max - log_s
    out = tl.abs(out)
    tl.store(Out + pid * dim_size + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        if x.dim() < 2:
            x = x.reshape(1, x.shape[0])
            shape = x.shape
        dim_size = shape[-1]
        outer_size = x.numel() // dim_size
        out = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(dim_size)
        _logsoftmax_abs_kernel[(outer_size,)](
            x,
            out,
            dim_size,
            outer_size,
            BLOCK=BLOCK,
            num_warps=8,
        )
        return out
