import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avg_pool3d_kernel(
    x_ptr, out_ptr,
    N, C, D, H, W,
    OD, OH, OW,
    BLOCK_D: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    # Each program handles one (n, c, od, oh, ow) output element.
    pid = tl.program_id(0)
    ow = pid % OW
    oh = (pid // OW) % OH
    od = (pid // (OW * OH * OD)) % OD
    c = (pid // (OW * OH * OD)) % C
    n = pid // (OW * OH * OD * C)

    d_start = (od * D) // OD
    d_end = ((od + 1) * D) // OD
    h_start = (oh * H) // OH
    h_end = ((oh + 1) * H) // OH
    w_start = (ow * W) // OW
    w_end = ((ow + 1) * W) // OW

    total = tl.zeros((BLOCK_D, BLOCK_H, BLOCK_W), dtype=tl.float32)
    for d in range(d_start, d_end, BLOCK_D):
        d_off = tl.arange(0, BLOCK_D)
        d_mask = (d + d_off) < d_end
        for h in range(h_start, h_end, BLOCK_H):
            h_off = tl.arange(0, BLOCK_H)
            h_mask = (h + h_off) < h_end
            for w in range(w_start, w_end, BLOCK_W):
                w_off = tl.arange(0, BLOCK_W)
                w_mask = (w + w_off) < w_end
                idx = ((n * C + c) * D + (d + d_off)[:, None, None]) * H * W \
                    + (h + h_off)[None, :, None] * W \
                    + (w + w_off)[None, None, :]
                mask = d_mask[:, None, None] & h_mask[None, :, None] & w_mask[None, None, :]
                vals = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
                total += vals

    count = (d_end - d_start) * (h_end - h_start) * (w_end - w_start)
    result = tl.sum(total) / count
    out_idx = ((n * C + c) * OD + od) * OH * OW + oh * OW + ow
    tl.store(out_ptr + out_idx, result.to(x_ptr.dtype.element_ty))


@triton.jit
def _cumprod_kernel(
    x_ptr, out_ptr,
    N, C, OD, OH, OW,
):
    # cumprod along dim 0 (N). Each program handles one (c, od, oh, ow) column.
    pid = tl.program_id(0)
    col = pid
    stride = C * OD * OH * OW
    acc = 1.0
    for n in range(N):
        idx = n * stride + col
        val = tl.load(x_ptr + idx).to(tl.float32)
        acc = acc * val
        tl.store(out_ptr + idx, acc.to(x_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_channels, output_size):
        super().__init__()
        self.output_size = output_size

    def forward(self, x):
        N, C, D, H, W = x.shape
        OD, OH, OW = self.output_size
        device = x.device
        pooled = torch.empty((N, C, OD, OH, OW), dtype=x.dtype, device=device)
        out = torch.empty((N, C, OD, OH, OW), dtype=x.dtype, device=device)

        # Kernel 1: adaptive avg pool3d (vectorized 3D block loads)
        total_out = N * C * OD * OH * OW
        grid1 = (total_out,)
        _adaptive_avg_pool3d_kernel[grid1](
            x, pooled, N, C, D, H, W, OD, OH, OW,
            BLOCK_D=4, BLOCK_H=4, BLOCK_W=4,
        )

        # Kernel 2: cumprod along dim 0 (sequential dependency)
        cols = C * OD * OH * OW
        grid2 = (cols,)
        _cumprod_kernel[grid2](
            pooled, out, N, C, OD, OH, OW,
        )

        return out
