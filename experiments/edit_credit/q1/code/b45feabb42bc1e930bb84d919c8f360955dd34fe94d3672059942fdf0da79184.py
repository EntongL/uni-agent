import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_argmax_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    # load the full row (N elements) and apply silu
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    # silu: x * sigmoid(x)
    silu = x * tl.sigmoid(x)
    # argmax over the row
    best_val = tl.max(silu)
    # index of first occurrence of max
    # use where to find first index where silu == best_val
    eq = (silu == best_val) & mask
    # argmax returns first max index; use sum of indices where eq and no earlier eq
    # simpler: argmax via where + min index
    idx = tl.where(eq, cols, N)
    result = tl.min(idx)
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        # flatten to 2D: (batch, -1)
        batch = shape[0]
        n = x.element_size()  # not needed
        n_elem = 1
        for s in shape[1:]:
            n_elem *= s
        x2 = x.view(batch, n_elem)
        out = torch.empty(batch, device=x.device, dtype=torch.int64)
        # choose block size >= n_elem, power of 2
        block_n = 1
        while block_n < n_elem:
            block_n *= 2
        _silu_argmax_kernel[(batch,)](x2, out, n_elem, BLOCK_N=block_n)
        return out
