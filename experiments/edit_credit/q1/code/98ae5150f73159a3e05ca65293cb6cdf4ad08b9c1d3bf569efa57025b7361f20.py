import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avg_pool3d_kernel(
    x_ptr, out_ptr,
    N, C, D, H, W,
    OD, OH, OW,
    BLOCK: tl.constexpr,
):
    # Each program handles one (n, c, od, oh, ow) output element.
    pid = tl.program_id(0)
    # output layout: [N, C, OD, OH, OW]
    ow = pid % OW
    oh = (pid // OW) % OH
    od = (pid // (OW * OH)) % OD
    c = (pid // (OW * OH * OD)) % C
    n = pid // (OW * OH * OD * C)

    # input spatial dims D, H, W; output OD, OH, OW
    # adaptive avg pool: for each output index, compute input range
    # input_start = floor(i * in_size / out_size)
    # input_end = floor((i + 1) * in_size / out_size)
    d_start = (od * D) // OD
    d_end = ((od + 1) * D) // OD
    h_start = (oh * H) // OH
    h_end = ((oh + 1) * H) // OH
    w_start = (ow * W) // OW
    w_end = ((ow + 1) * W) // OW

    total = tl.zeros((), dtype=tl.float32)
    count = 0
    for d in range(d_start, d_end):
        for h in range(h_start, h_end):
            for w in range(w_start, w_end):
                idx = ((n * C + c) * D + d) * H * W + h * W + w
                total += tl.load(x_ptr + idx).to(tl.float32)
                count += 1

    result = total / count
    out_idx = ((n * C + c) * OD + od) * OH * OW + oh * OW + ow
    tl.store(out_ptr + out_idx, result.to(x_ptr.dtype.element_ty))


@triton.jit
def _cumprod_kernel(
    x_ptr, out_ptr,
    N, C, OD, OH, OW,
    BLOCK: tl.constexpr,
):
    # cumprod along dim 0 (N). Each program handles one (c, od, oh, ow) column.
    pid = tl.program_id(0)
    # column index over C*OD*OH*OW
    col = pid
    # iterate over N
    acc = 1.0
    for n in range(N):
        idx = n * (C * OD * OH * OW) + col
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

        # Kernel 1: adaptive avg pool3d
        total_out = N * C * OD * OH * OW
        grid1 = (total_out,)
        _adaptive_avg_pool3d_kernel[grid1](
            x, pooled, N, C, D, H, W, OD, OH, OW,
            BLOCK=1,
        )

        # Kernel 2: cumprod along dim 0
        cols = C * OD * OH * OW
        grid2 = (cols,)
        _cumprod_kernel[grid2](
            pooled, out, N, C, OD, OH, OW,
            BLOCK=1,
        )

        return out
