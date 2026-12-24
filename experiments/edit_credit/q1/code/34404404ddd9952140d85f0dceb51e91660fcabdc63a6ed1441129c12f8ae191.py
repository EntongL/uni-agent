import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_pool_kernel(
    x_ptr,       # [B, C, H, W]  contiguous float32
    idx_ptr,     # [B, C, NF, W] contiguous int64
    out_ptr,     # [B, C, Pj, Pi] contiguous float32
    B, C, H, W, NF, Pj, Pi,
    # constants
    HBLK: tl.constexpr,  # NF / Pj  (h-block height)
    WBLK: tl.constexpr,  # W / Pi   (w-block width)
    BSIZE: tl.constexpr,
):
    pid_bc = tl.program_id(0)
    pid_pq = tl.program_id(1)

    # de-interleave (b,c) -> pid_bc
    c = pid_bc % C
    b = pid_bc // C

    # de-interleave (p,q) -> pid_pq
    q = pid_pq % Pi
    p = pid_pq // Pi

    h0 = p * HBLK
    w0 = q * WBLK

    dh = tl.arange(0, HBLK)
    dw = tl.arange(0, WBLK)

    # indices: idx_ptr[b, c, h0+dh, w0+dw]  shape [HBLK, WBLK]
    idx_base = idx_ptr + (b * C + c) * NF * W + h0 * W + w0
    idx_2d = tl.load(idx_base[None, :] + dh[:, None] * W + dw[None, :])  # [HBLK, WBLK] int64

    # x values: x[b, c, idx, w0+dw]
    # For each (dh, dw): x[b, c, idx[dh,dw], w0+dw]
    # x_ptr offset: ((b*C + c) * H + idx) * W + (w0 + dw)
    x_base = x_ptr + (b * C + c) * H * W
    # idx_2d is [HBLK, WBLK]; dw is [WBLK]
    # x_val[dh, dw] = x_ptr[(b*C+c)*H*W + idx_2d[dh,dw]*W + w0 + dw]
    dw_off = w0 + dw[None, :]  # [1, WBLK]
    idx_off = idx_2d.to(tl.int32) * W  # [HBLK, WBLK]
    x_val = tl.load(x_base[None, :] + idx_off + dw_off)  # [HBLK, WBLK]

    # sum over both dims
    s = tl.sum(x_val)  # scalar
    total = HBLK * WBLK
    out_val = s / total

    out_idx = ((b * C + c) * Pj + p) * Pi + q
    tl.store(out_ptr + out_idx, out_val)


class ModelNew(nn.Module):
    def __init__(self, num_features, gather_dim, pool_output_size):
        super().__init__()
        self.num_features = num_features
        self.gather_dim = gather_dim
        self.pool_output_size = pool_output_size

    def forward(self, x, indices):
        B, C, H, W = x.shape
        NF = self.num_features
        Pj, Pi = self.pool_output_size

        x_c = x.contiguous()
        idx_c = indices.contiguous()

        out = torch.empty((B, C, Pj, Pi), dtype=x.dtype, device=x.device)

        HBLK = NF // Pj
        WBLK = W // Pi

        grid = (B * C, Pj * Pi)

        _gather_pool_kernel[grid](
            x_c, idx_c, out,
            B, C, H, W, NF, Pj, Pi,
            HBLK=HBLK,
            WBLK=WBLK,
            BSIZE=1,
        )
        return out
