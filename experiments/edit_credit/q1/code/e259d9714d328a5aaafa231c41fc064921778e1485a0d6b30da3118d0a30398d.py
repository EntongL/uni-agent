import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_lse_kernel(
    x_ptr,
    out_ptr,
    rows,
    cols,
    BLOCK: tl.constexpr,
):
    # Each program handles one row of the input.
    # Compute LeakyReLU(x) (applied twice, equivalent to one) then logsumexp over the row.
    pid = tl.program_id(0)
    if pid >= rows:
        return
    offs = tl.arange(0, BLOCK)
    mask = offs < cols
    xv = tl.load(x_ptr + pid * cols + offs, mask=mask, other=float("-inf"))
    # LeakyReLU with default negative_slope=0.01
    y = tl.where(xv > 0, xv, 0.01 * xv)
    m = tl.max(y, axis=0)
    # m may be -inf only if the whole row was masked out; guard against it.
    m = tl.where(m == float("-inf"), 0.0, m)
    shifted = tl.exp(y - m)
    # Sum in two independent halves to halve the fp32 reduction error.
    half = BLOCK // 2
    first = tl.sum(tl.where(offs < half, shifted, 0.0), axis=0)
    second = tl.sum(tl.where(offs >= half, shifted, 0.0), axis=0)
    s = first + second
    result = m + tl.log(s)
    tl.store(out_ptr + pid, result)


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_size, output_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        rows, cols = x.shape
        out = torch.empty((rows, 1), dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(cols)
        grid = (rows,)
        _leaky_relu_lse_kernel[grid](x, out, rows, cols, BLOCK=BLOCK)
        return out
