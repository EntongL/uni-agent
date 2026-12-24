import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxmul_kernel(X, Y, C, G, HW, scaling_factor,
                   BLK: tl.constexpr, NUM_C: tl.constexpr, NUM_PROG: tl.constexpr):
    # X is contiguous with shape (G, C, HW).  Load the (NUM_C, BLK) block, reduce
    # the max over channels (axis 0 -> per hw), then y = x * scaling_factor * xmax.
    #   x[g, c, hw] = X + g * C * HW + c * HW + hw
    tile_cnt = tl.cdiv(HW, BLK)
    offs_c = tl.arange(0, NUM_C)
    g = tl.program_id(0)
    while g < G * tile_cnt:
        grp = g // tile_cnt
        hwt = g % tile_cnt
        hw0 = hwt * BLK
        offs_hw = hw0 + tl.arange(0, BLK)
        mask_hw = offs_hw < HW
        ptr = X + grp * C * HW + offs_c[:, None] * HW + offs_hw[None, :]
        mask = mask_hw[None, :]
        xblock = tl.load(ptr, mask=mask, other=float('-inf'))
        mx = tl.max(xblock, axis=0)
        out = xblock * scaling_factor * mx[None, :]
        tl.store(Y + grp * C * HW + offs_c[:, None] * HW + offs_hw[None, :], out, mask=mask)
        g += NUM_PROG


# DIAGNOSTIC-ONLY kernels (no masked loads, 1D/2D contiguous reads, small tiles).
@triton.jit
def _diag_global_max(x_ptr, out_ptr, N, BLK: tl.constexpr):
    base = x_ptr + tl.program_id(0) * BLK
    m = tl.full([BLK], float("-inf"), tl.float32)
    for k in range(0, N, BLK):
        v = tl.load(base + k)
        m = tl.maximum(m, v)
    tl.store(out_ptr + tl.program_id(0), tl.max(m, 0))


@triton.jit
def _diag_max_over_c(x_ptr, out_ptr, G, C, HW, HWBLK: tl.constexpr, CBLK: tl.constexpr):
    b = tl.program_id(0)
    hwt = tl.program_id(1)
    hw0 = hwt * HWBLK
    offs_c = tl.arange(0, CBLK)
    offs_hw = hw0 + tl.arange(0, HWBLK)
    xv = tl.load(x_ptr + b * C * HW + offs_c[:, None] * HW + offs_hw[None, :])  # (CBLK,HWBLK)
    tl.store(out_ptr + b * HW + hw0 + tl.arange(0, HWBLK), tl.max(xv, axis=0))


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.scaling_factor = scaling_factor
        self.dims = dims

    def forward(self, x):
        x = x.contiguous()
        dims = self.dims
        ndim = x.dim()
        C = int(x.shape[dims])
        G = 1
        HW = 1
        for i in range(ndim):
            if i < dims:
                G *= int(x.shape[i])
            elif i > dims:
                HW *= int(x.shape[i])

        # mxc: per (b,hw) max over channels via the PROVEN 2D block + tl.max(axis=0)
        mxc = torch.empty(G * HW, device=x.device, dtype=torch.float32)
        HWBLK = 256
        CBLK = triton.next_power_of_2(C)
        _diag_max_over_c[(G, HW // HWBLK)](x, mxc, G, C, HW, HWBLK, CBLK)

        # mxg: global max via the canonical masked 2D (C,HWBLK) tile (faithful to real kernel)
        mxg = torch.empty(C * HW, device=x.device, dtype=torch.float32)
        BLK = 256
        NUM_C = triton.next_power_of_2(C)
        NUM_PROG = 256
        _maxmul_kernel[(NUM_PROG,)](x, mxg, C, G, HW, self.scaling_factor,
                                    BLK=BLK, NUM_C=NUM_C, NUM_PROG=NUM_PROG)

        # mxgc: my 1D long-contiguous-loop global max
        mxgc = torch.empty(1, device=x.device, dtype=torch.float32)
        _diag_global_max[(1,)](x, mxgc, G * C * HW, 256)

        return [mxc, mxg, mxgc]
