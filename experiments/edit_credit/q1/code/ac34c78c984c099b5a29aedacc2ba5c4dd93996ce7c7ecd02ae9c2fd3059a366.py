import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hs_avgpool1d_kernel(
    x_ptr, out_ptr,
    B, C, L, out_len, nrow,
    HALF,
    KC: tl.constexpr, SC: tl.constexpr,
    BL: tl.constexpr,
):
    # Fused Hardshrink -> AvgPool1d (nn.AvgPool1d include_pad=False semantics).
    # Grid = ceil(B*C / nrow) 1D programs; program p owns rows bc in
    # [p*nrow, min((p+1)*nrow, B*C)) (contiguous b at the same c).  nrow =
    # min(B*C, 65535 // out_len) is chosen so a program's total work
    # nrow*out_len <= 65535 while coreDim = ceil(B*C / nrow) <= 65535.
    #
    # The single per-program loop is over the OUTPUT POSITION i (0..out_len-1),
    # never a 2-D flat index, so every store is exact: out_flat = i +
    # out_row*out_len with out_row = r + (p*nrow)//C == bc (r = pid*nrow % C,
    # r < C, bc < C) -- no 2-D coverage hazard.  Per (row, i) the kernel loads
    # the KC window positions (j*S + i), applies hardshrink, and divides by the
    # count of in-bounds positions, exactly matching AvgPool1d.
    pid = tl.program_id(0)
    p0 = pid * nrow
    r = p0 % C
    base_row = (p0 // C) * C + r

    offs = tl.arange(0, KC)
    for i0 in tl.range(0, out_len, BL):
        i = i0 + tl.arange(0, BL)
        valid_i = i < out_len
        pos = i + offs[None, :] * SC
        valid = valid_i[:, None] & (pos >= 0) & (pos < L)
        out_row = base_row + tl.arange(0, nrow)
        x = tl.load(x_ptr + out_row[None, :] * L + pos,
                    mask=valid[:, None], other=0.0).to(tl.float32)
        hv = tl.where(tl.abs(x) > HALF, x, 0.0)
        acc = tl.sum(hv, 1)
        denom = tl.sum(valid.to(tl.float32), 1)
        res = acc / tl.where(denom > 0, denom, 1.0)
        tl.store(out_ptr + i + out_row * out_len, res,
                 mask=valid_i[:, None] & (out_row < B * C)[None, :])


class ModelNew(nn.Module):
    def __init__(self, hardshrink_lambda, kernel_size, stride):
        super().__init__()
        self.lambd = float(hardshrink_lambda)
        self.K = int(kernel_size)
        self.S = int(stride)
        self.HALF = float(abs(self.lambd))

    def forward(self, x):
        B, C, L = x.shape
        K = self.K
        S = self.S
        out_len = (L - K) // S + 1
        out = torch.empty((B, C, out_len), device=x.device, dtype=x.dtype)
        HALF = self.HALF
        row_count = B * C
        BL = 32
        if BL > 128 or (BL & (BL - 1)) != 0:
            raise RuntimeError("BL must be a power of two <= 128")
        if out_len <= 0:
            raise RuntimeError("empty output for this shape")
        nrow = min(row_count, 65535 // out_len)
        if nrow <= 0:
            raise RuntimeError("out_len exceeds the NPU launch limit")
        grid = (triton.cdiv(row_count, nrow),)
        if grid[0] > 65535:
            raise RuntimeError("coreDim exceeds the NPU launch limit")
        _hs_avgpool1d_kernel[grid](
            x, out, B, C, L, out_len, nrow, HALF, K, S, BL,
        )
        return out
