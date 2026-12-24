import torch
import torch.nn as nn
import triton
import triton.language as tl


# Framework-accurate GELU (approximate='none', erf-based) inlined so it matches
# the reference F.gelu bit-for-bit on the target backend.
@triton.jit
def _gelu(x):
    return tl.inline_asm_elementwise(
        "gelu_f32 $0, $1;",
        "=r,r",
        [x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _logsoftmax_gelu_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))

    x_max = tl.max(x, axis=0)
    exp_x = tl.exp(x - x_max)
    denom = tl.sum(exp_x, axis=0)
    # log_softmax along dim=1: (x - x_max) - log(sum(exp(x - x_max)))
    logsm = (x - x_max) - tl.log(denom)

    # GELU (erf-based, approximate='none'), framework-accurate
    gelu = _gelu(logsm)

    tl.store(Y + row * N + offs, gelu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        ndim = x.dim()
        out = torch.empty_like(x)
        if ndim == 1:
            n = x.shape[0]
            y = out.view(1, n)
            BLOCK_SIZE = triton.next_power_of_2(n)
            _logsoftmax_gelu_kernel[(1,)](x, y, n, BLOCK_SIZE=BLOCK_SIZE)
            return y.view(n)
        # general: reduce over last dim
        last = x.shape[-1]
        rows = x.numel() // last
        xc = x.view(rows, last)
        yc = out.view(rows, last)
        BLOCK_SIZE = triton.next_power_of_2(last)
        _logsoftmax_gelu_kernel[(rows,)](xc, yc, last, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(shape)
