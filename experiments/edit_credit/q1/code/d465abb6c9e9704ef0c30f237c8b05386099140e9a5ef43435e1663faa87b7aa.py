import torch
import torch.nn as nn
import triton
import triton.language as tl


# Operator: y[b, 0, h, w] = torch.all(x, dim=1, keepdim=True)[b, 0, h, w]
# x shape (B, C, H, W) with C reduced; keepdim keeps a size-1 channel axis.
# torch.all over dim=1: out[b, 0, h, w] = all over c of (x[b, c, h, w] != 0).
# For C == 1 this is simply (x[b, 0, h, w] != 0), elementwise.


@triton.jit
def _all_reduce_dim1_kernel(
    x_ptr,              # *fp, input  (B, C, H, W) contiguous
    out_ptr,            # *i1        output (B, 1, H, W) contiguous
    B, C, H, W,         # ints
    TOTAL_OUT,          # B*H*W  (number of output rows after removing kept dim)
    TILE_N: tl.constexpr,
):
    base = tl.program_id(0) * TILE_N
    offs_n = base + tl.arange(0, TILE_N)          # index into flattened out (B*H*W)
    valid = offs_n < TOTAL_OUT

    HW = H * W
    b = offs_n // HW
    rem = offs_n % HW
    h = rem // W
    w = rem % W

    # x strides (contiguous): sb=C*H*W, sc=H*W, sh=W, sw=1
    HWi = HW
    CWi = C * HW
    # element base for (b, c, h, w)
    base_addr = b * CWi + h * W + w               # c=0 offset within this (b,h,w)

    acc_valid = tl.full((TILE_N,), 1, tl.int1)   # start True; AND across c
    for c in tl.range(0, C):
        addr = base_addr + c * HWi
        xv = tl.load(x_ptr + addr, mask=valid, other=0.0)
        nz = (xv != 0)                            # int1 nonzero mask
        acc_valid = acc_valid & nz                # tl.all logical over reduction axis

    # write bool result; keep other rows masked
    tl.store(out_ptr + offs_n, acc_valid.to(tl.int8), mask=valid)


@triton.jit
def _identity_nonzero_kernel(
    x_ptr,              # *fp, input (B,1,H,W) contiguous
    out_ptr,            # *i1        output (B,1,H,W) contiguous
    TOTAL,              # B*H*W
    TILE_N: tl.constexpr,
):
    pid0 = tl.program_id(0)
    offs = pid0 * TILE_N + tl.arange(0, TILE_N)
    valid = offs < TOTAL
    xv = tl.load(x_ptr + offs, mask=valid, other=0.0)
    nz = (xv != 0).to(tl.int8)
    tl.store(out_ptr + offs, nz, mask=valid)


def _grid_total(total, tile_n):
    return (total + tile_n - 1) // tile_n


class ModelNew(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.identity = nn.Identity(input_dim)
        self._input_dim = input_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        # expected ndim 4: (B, C, H, W); reference reduces dim=1 with keepdim.
        # Reference get_inputs gives (B=64, C=1, H=1024, W=128).
        B, C, H, W = x.shape[0], x.shape[1], x.shape[2], x.shape[3]
        out = torch.empty((B, 1, H, W), device=x.device, dtype=torch.bool)

        TILE_N = 1024
        if C == 1:
            total = B * H * W
            g = _grid_total(total, TILE_N)
            # keep grid <= 65535 by enlarging tile if needed
            while g > 65535 and TILE_N < (1 << 20):
                TILE_N *= 2
                g = _grid_total(total, TILE_N)
            _identity_nonzero_kernel[(g,)](x, out, total, TILE_N=TILE_N)
        else:
            total_out = B * H * W
            g = _grid_total(total_out, TILE_N)
            while g > 65535 and TILE_N < (1 << 20):
                TILE_N *= 2
                g = _grid_total(total_out, TILE_N)
            _all_reduce_dim1_kernel[(g,)](x, out, B, C, H, W, total_out, TILE_N=TILE_N)

        return out
