import torch
import torch.nn as nn
import triton
import triton.language as tl


# Number of boundaries carried by the reference (bucketize boundary list length).
# Kept as a compile-time-ish launch arg; kernel masks kb < BKN so any length works.
_BOUND_KW_DEFAULT = 8  # next power-of-two >= observed boundary count (5)


def _ceil_div(a, b):
    return (a + b - 1) // b


@triton.jit
def _bucketize_and_kernel(
    x_ptr, y_ptr, b_ptr, out_ptr,
    n_elem, bkn,
    BLOCK_X: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_X + tl.arange(0, BLOCK_X)
    mask = offs < n_elem

    x = tl.load(x_ptr + offs, mask=mask, other=float("-inf"))
    y = tl.load(y_ptr + offs, mask=mask, other=float("-inf"))

    kb = tl.arange(0, BLOCK_B)
    bmask = kb < bkn
    # broadcast boundaries: [BLOCK_B]
    b = tl.load(b_ptr + kb, mask=bmask, other=float("inf")).to(tl.float32)

    # right=False bucketize: index = count of boundaries strictly less than value.
    # x_row [BLOCK_X, 1], b_row [1, BLOCK_B] -> compare b[k] < x[i]
    xb = tl.sum((b[None, :] < x[:, None]).to(tl.int32), 1)  # [BLOCK_X]
    yb = tl.sum((b[None, :] < y[:, None]).to(tl.int32), 1)  # [BLOCK_X]

    res = ((xb == yb) & (xb > 0)).to(tl.int1)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, boundaries):
        super().__init__()
        self.boundaries = nn.Parameter(torch.tensor(boundaries, dtype=torch.float32),
                                       requires_grad=False)

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        b = self.boundaries.contiguous()

        n_elem = x.numel()
        n_b = b.numel()

        BLOCK_B = max(triton.next_power_of_2(int(n_b)), 1)
        BLOCK_X = 256

        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)

        grid = (_ceil_div(n_elem, BLOCK_X),)
        _bucketize_and_kernel[grid](
            x, y, b, out,
            n_elem, n_b,
            BLOCK_X=BLOCK_X, BLOCK_B=BLOCK_B,
        )
        return out
