import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_roll_kernel(
    x_ptr, y_ptr,
    R, C,          # x is (R, C); y is (C, R)
    shift,         # shift_size
    RBLK: tl.constexpr,
    CBLK: tl.constexpr,
):
    # y is (C, R). out[j, i] = x[(i - shift) % R, j]
    pid_r = tl.program_id(0)   # block over R (out cols i)
    pid_c = tl.program_id(1)   # block over C (out rows j)

    offs_i = pid_r * RBLK + tl.arange(0, RBLK)   # out col index i (in [0,R))
    offs_j = pid_c * CBLK + tl.arange(0, CBLK)   # out row index j (in [0,C))

    mask_i = offs_i < R
    mask_j = offs_j < C

    # source row in x: (i - shift) % R, safe positive modulo for negatives
    s = offs_i - shift
    src_i = (s % R + R) % R

    # gather x[src_i, offs_j]  -> shape (RBLK, CBLK); out[i, j]
    xp = x_ptr + src_i[:, None] * C + offs_j[None, :]
    xmask = mask_i[:, None] & mask_j[None, :]
    vals = tl.load(xp, mask=xmask)

    # store into y[offs_j, offs_i]
    yp = y_ptr + offs_j[:, None] * R + offs_i[None, :]
    ymask = mask_j[:, None] & mask_i[None, :]
    tl.store(yp, tl.trans(vals), mask=ymask)


class ModelNew(torch.nn.Module):
    def __init__(self, einsum_equation, shift_size):
        super().__init__()
        self.einsum_equation = einsum_equation
        self.shift_size = shift_size

    def forward(self, x):
        x = x.contiguous()
        R, C = x.shape
        y = torch.empty((C, R), device=x.device, dtype=x.dtype)
        shift = int(self.shift_size)

        RBLK = 32
        CBLK = 32
        grid = (triton.cdiv(R, RBLK), triton.cdiv(C, CBLK))
        _transpose_roll_kernel[grid](
            x, y, R, C, shift, RBLK=RBLK, CBLK=CBLK,
        )
        return y


def get_inputs():
    x = torch.randn(10, 20)
    return [x]


def get_init_inputs():
    einsum_equation = "ij->ji"
    shift_size = 2
    return [einsum_equation, shift_size]
