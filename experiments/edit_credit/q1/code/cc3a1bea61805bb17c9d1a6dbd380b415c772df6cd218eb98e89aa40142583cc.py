import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_pool_kernel(
    x_ptr, idx_ptr, out_ptr,
    xb, xc, xh, xw,
    ib, ic, im, iw,
    ob, oc, om, on,
    POH, POW, BH, BW,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)
    c = tl.program_id(3)

    # source gathered-row window [mH0, mH0+BH) -> out-h pid_m
    # source col window [nW0, nW0+BW) -> out-w pid_n
    mH0 = pid_m * BH
    nW0 = pid_n * BW

    offs_m = mH0 + tl.arange(0, BLOCK_M)
    offs_n = nW0 + tl.arange(0, BLOCK_N)

    # gather index for source element x[b, c, m, gidx]
    idx_off = ib * b + ic * c + im * offs_m[:, None] + iw * offs_n[None, :]
    gidx = tl.load(idx_ptr + idx_off)

    # x[b, c, m, gidx]
    x_off = xb * b + xc * c + xh * offs_m[:, None] + xw * gidx
    vals = tl.load(x_ptr + x_off)

    # mean over the whole (BH x BW) window -> one scalar per output element
    acc = tl.sum(vals, 0)
    acc = tl.sum(acc)
    res = acc / (BH * BW)

    out_off = ob * b + oc * c + om * pid_m + on * pid_n
    tl.store(out_ptr + out_off, res)


class ModelNew(nn.Module):
    def __init__(self, num_features, gather_dim, pool_output_size):
        super().__init__()
        self.num_features = num_features
        self.gather_dim = gather_dim
        self.pool_output_size = tuple(pool_output_size)

    def forward(self, x, indices):
        B, C, H, W = x.shape
        POH, POW = self.pool_output_size

        out = torch.empty((B, C, POH, POW), device=x.device, dtype=x.dtype)

        BH = H // POH
        BW = W // POW
        BLOCK_M = max(1, triton.next_power_of_2(BH))
        BLOCK_N = max(1, triton.next_power_of_2(BW))

        xs = x.stride()
        is_ = indices.stride()
        os_ = out.stride()

        grid = (POH, POW, B, C)
        _gather_pool_kernel[grid](
            x, indices, out,
            xs[0], xs[1], xs[2], xs[3],
            is_[0], is_[1], is_[2], is_[3],
            os_[0], os_[1], os_[2], os_[3],
            POH, POW, BH, BW,
            BLOCK_M, BLOCK_N,
        )
        return out
