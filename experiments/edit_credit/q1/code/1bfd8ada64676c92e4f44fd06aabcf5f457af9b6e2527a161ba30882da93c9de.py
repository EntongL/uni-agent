import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sigmoid_kernel(X_ptr, OUT_ptr,
                            N,
                            BLOCK_N: tl.constexpr):
    # Each program handles one row (one index along dim 0)
    row_idx = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    # Load the row with 0 for masked (we'll handle max separately)
    x_raw = tl.load(X_ptr + row_idx * N + cols, mask=mask, other=float('-inf'))

    # Softmax: subtract max, exp, normalize
    m = tl.max(x_raw, 0)
    # exp(x - max)
    e = tl.exp(x_raw - m)
    # For masked positions where x_raw was -inf, e will be 0
    s = tl.sum(e, 0)
    sm = e / s

    # Sigmoid
    out = tl.sigmoid(sm)

    tl.store(OUT_ptr + row_idx * N + cols, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        OUT = torch.empty_like(x, device=x.device, dtype=x.dtype)
        BLOCK_N = triton.next_power_of_2(N)
        _softmax_sigmoid_kernel[(M,)](x, OUT, N, BLOCK_N=BLOCK_N)
        return OUT
