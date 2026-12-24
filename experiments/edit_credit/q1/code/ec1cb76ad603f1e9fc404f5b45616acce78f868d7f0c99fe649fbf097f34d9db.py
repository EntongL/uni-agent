import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_logsoftmax_kernel(
    x_ptr,
    y_ptr,
    M,
    N,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    base = row * N + offs

    x = tl.load(x_ptr + base, mask=mask, other=float("-inf"))
    # SiLU: x * sigmoid(x)
    sig = tl.sigmoid(x)
    h = x * sig
    # log-softmax over dim=1
    mx = tl.max(h, 0)
    ex = tl.exp(h - mx)
    s = tl.sum(ex, 0)
    out = h - mx - tl.log(s)
    tl.store(y_ptr + base, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        y = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(N)
        _silu_logsoftmax_kernel[(M,)](
            x, y, M, N, BLOCK_N=BLOCK_N
        )
        return y
