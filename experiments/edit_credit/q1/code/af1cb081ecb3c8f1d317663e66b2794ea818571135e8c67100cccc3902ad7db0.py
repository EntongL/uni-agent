import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_pad1d_kernel(X, Y,
                            R, C,
                            PL, PR,
                            pad_value,
                            BLOCK_SIZE: tl.constexpr):
    # X is a contiguous (R, C) tensor.  The reference does
    #   torch.transpose(x, 0, 1)  ->  (C, R)
    #   ConstantPad1d((PL, PR), pad_value)  ->  (C, R + PL + PR)
    #   flatten  ->  1D of length C * (R + PL + PR)
    # We fuse the transpose and the 1D pad into a single kernel.  Each program
    # handles one output row r (a row of the transposed tensor, i.e. a column of
    # X) and writes the padded row of length R + PL + PR into the flat output Y.
    r = tl.program_id(0)
    c0 = tl.program_id(1) * BLOCK_SIZE
    cols = c0 + tl.arange(0, BLOCK_SIZE)
    Rp = R + PL + PR
    mask = cols < Rp
    src = cols - PL
    valid = (src >= 0) & (src < R)
    # transposed[r, src] == X[src, r]  (X is row-major (R, C))
    x = tl.load(X + src * C + r, mask=valid, other=0.0)
    out = tl.where(valid, x, pad_value)
    tl.store(Y + r * Rp + cols, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim1, dim2, pad_size, pad_value):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2
        self.pad_size = tuple(pad_size)
        self.pad_value = pad_value

    def forward(self, x):
        # Mirror the reference: transpose(x, dim1, dim2) then ConstantPad1d along
        # the last dimension, then flatten to 1D.  The transpose and the 1D pad
        # are both performed inside the Triton kernel (no torch.transpose /
        # torch.nn.ConstantPad1d), so the whole op is a single Triton launch.
        x2 = x.contiguous()
        R, C = x2.shape
        PL, PR = self.pad_size
        Rp = R + PL + PR
        y = torch.empty((C * Rp,), dtype=x2.dtype, device=x2.device)
        BLOCK_SIZE = 128
        grid = (C, triton.cdiv(Rp, BLOCK_SIZE))
        _transpose_pad1d_kernel[grid](x2, y, R, C, PL, PR, self.pad_value,
                                      BLOCK_SIZE=BLOCK_SIZE)
        return y
