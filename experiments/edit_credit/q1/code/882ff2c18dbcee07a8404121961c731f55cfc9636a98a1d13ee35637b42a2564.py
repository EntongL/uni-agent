import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference operator (Model.forward):
#   sqrt_x = torch.sqrt(x[:, :sqrt_dim])
#   out    = torch.logical_or(sqrt_x, x[:, sqrt_dim : sqrt_dim + logical_or_dim])
# For this episode sqrt_dim == logical_or_dim (SD == LD). torch.logical_or on floats
# is elementwise (a != 0) | (b != 0); torch.sqrt of a negative is NaN and NaN != 0 is
# True, so the faithful per-lane form  sa = sqrt(a); (sa != 0) | (b != 0)  matches torch.
#   operand a source col = j            (j in [0, SD))
#   operand b source col = SD + j       (j in [0, LD) == [0, SD))
# Output bool tensor shape (M, SD). Source row stride = full input_dim.


@triton.jit
def _sqrt_lor_kernel(
    x_ptr,        # *fp32 source, row-major, row stride SRC_LD
    out_ptr,      # *i8 bool storage, row-major, row stride SD
    M,            # rows (batch)
    SRC_LD,       # source row stride (== input_dim)
    SD,           # sqrt_dim == logical_or_dim == OUT_COLS
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)

    rm = rows < M
    cm = cols < SD
    mask = rm[:, None] & cm[None, :]

    # operand a = x[row, col]; sa = sqrt(a)  (negative -> NaN, NaN != 0 -> True)
    a_off = rows[:, None] * SRC_LD + cols[None, :]
    a = tl.load(x_ptr + a_off, mask=mask, other=0.0)
    sa = tl.sqrt(a)

    # operand b = x[row, SD + col]
    b_off = rows[:, None] * SRC_LD + (SD + cols)[None, :]
    b = tl.load(x_ptr + b_off, mask=mask, other=0.0)

    res = (sa != 0.0) | (b != 0.0)
    tl.store(out_ptr + rows[:, None] * SD + cols[None, :], res.to(tl.int8), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, sqrt_dim, logical_or_dim):
        super().__init__()
        self.input_dim = int(input_dim)
        self.sqrt_dim = int(sqrt_dim)
        self.logical_or_dim = int(logical_or_dim)

    def forward(self, x):
        x = x.contiguous()
        M = int(x.shape[0])
        SRC_LD = int(x.shape[1])
        SD = int(self.sqrt_dim)

        out = torch.empty((M, SD), dtype=torch.bool, device=x.device)
        if M == 0 or SD == 0:
            return out

        BM = 32
        # SD is small in this family (16); choose a fixed power-of-two tile that fully
        # covers SD so the column grid stays a clean single tile with no clamping.
        BN = 32 if SD <= 32 else 64
        grid = (triton.cdiv(M, BM), triton.cdiv(SD, BN))
        _sqrt_lor_kernel[grid](x, out, M, SRC_LD, SD, BM, BN)
        return out
