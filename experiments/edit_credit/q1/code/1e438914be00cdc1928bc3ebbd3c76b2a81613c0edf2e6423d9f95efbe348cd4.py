import torch
import torch.nn as nn
import triton
import triton.language as tl


# nn.AdaptiveAvgPool1d(1) over width W == mean over the W axis, then unsqueeze(2).
# Input (B, C, W) contiguous -> output (B, C, 1, 1) == row-mean flattened (B*C,).
# One program reduces RPB contiguous rows at once; each row mean over W kept in fp32.
@triton.jit
def _avgpool1d_unsq_kernel(
    x_ptr,          # (B*C, W) contiguous view of input rows
    out_ptr,        # (B*C,) contiguous row means, dtype same as x
    ROWS,           # total rows = B*C
    W,              # width
    invW,           # python float reciprocal of W folded host-side
    RPB: tl.constexpr,      # rows per program block
    WT: tl.constexpr,       # power-of-2 >= W
):
    rp0 = tl.program_id(0) * RPB
    ridx = rp0 + tl.arange(0, RPB)          # [RPB] row ids
    widx = tl.arange(0, WT)                 # [WT]
    # address for 2D tile [RPB, WT]: row-major into (ROWS, W) rowspace
    addr2d = ridx[:, None].to(tl.int64) * W + widx[None, :]
    loadmask = (ridx[:, None] < ROWS) & (widx[None, :] < W)
    blk = tl.load(x_ptr + addr2d, mask=loadmask, other=0.0).to(tl.float32)  # [RPB, WT]
    rowsum = tl.sum(blk, axis=1) * invW                                        # [RPB] fp32
    orow = rp0 + tl.arange(0, RPB)
    tl.store(out_ptr + orow, rowsum.to(out_ptr.dtype.element_ty), mask=(orow < ROWS))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, W = x.shape
        xr = x.reshape(B * C, W).contiguous()
        ROWS = B * C
        dev = x.device
        out_row = torch.empty((ROWS,), device=dev, dtype=x.dtype)

        WT = triton.next_power_of_2(int(W))
        # Choose rows-per-program so the [RPB, WT] tile stays near a fixed element budget,
        # then clamp the scalar to sane bounds with plain conditionals.
        TARGET_ELEMS = 2048          # desired RPB*WT budget
        RPB_CAP = 8
        RPB_FLOOR = 1
        rpb_by_budget = TARGET_ELEMS // WT
        if rpb_by_budget > RPB_CAP:
            rpb_by_budget = RPB_CAP
        if rpb_by_budget < RPB_FLOOR:
            rpb_by_budget = RPB_FLOOR
        RPB = int(rpb_by_budget)
        nprog = (ROWS + RPB - 1) // RPB
        _avgpool1d_unsq_kernel[(nprog,)](
            xr, out_row, ROWS, W, float(1.0 / W),
            RPB=RPB, WT=WT,
        )
        return out_row.reshape(B, C, 1, 1)
