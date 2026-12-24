import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_normalize_kernel(
    X, O,
    B, S, D,
    inv_p,
    B_BLOCK: tl.constexpr,
):
    # each program handles one (i, k) output column, looping over the j (B) axis
    i = tl.program_id(0)
    k = tl.program_id(1)

    j = tl.arange(0, B_BLOCK)
    mask = j < B
    xvals = tl.load(X + (j * S + i) * D + k, mask=mask, other=0.0)
    absvals = tl.abs(xvals)
    sum_p = tl.sum(tl.where(mask, absvals ** inv_p, 0.0))
    norm = sum_p ** (-inv_p)

    out_vals = xvals * norm
    tl.store(O + (i * B + j) * D + k, out_vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, p):
        super().__init__()
        self.input_dim = input_dim
        self.p = float(p)

    def forward(self, x):
        x = x.contiguous()
        B, S, D = x.shape
        out = torch.empty((S, B, D), device=x.device, dtype=x.dtype)
        inv_p = 1.0 / self.p
        B_BLOCK = triton.next_power_of_2(B)
        _transpose_normalize_kernel[(S, D)](
            x, out, B, S, D, inv_p, B_BLOCK
        )
        return out
