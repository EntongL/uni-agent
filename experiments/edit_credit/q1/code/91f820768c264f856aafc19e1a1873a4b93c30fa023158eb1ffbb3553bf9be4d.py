import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool3d_kernel(
    x_ptr, out_ptr,
    N, C, H, W, D,
    kH, kW, kD,
    sH, sW, sD,
    pH, pW, pD,
    oH, oW, oD,
):
    pid = tl.program_id(0)
    od_total = oW * oD
    nc = pid // (oH * od_total)
    rem = pid % (oH * od_total)
    oh = rem // od_total
    rem = rem % od_total
    ow = rem // oD
    od = rem % oD
    n = nc // C
    c = nc % C

    ih0 = oh * sH - pH
    iw0 = ow * sW - pW
    id0 = od * sD - pD

    acc = tl.full([1], float('-inf'), dtype=tl.float32)
    for kh in tl.range(0, kH):
        for kw in tl.range(0, kW):
            for kd in tl.range(0, kD):
                ih = ih0 + kh
                iw = iw0 + kw
                id_ = id0 + kd
                valid = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W) & (id_ >= 0) & (id_ < D)
                val = tl.load(x_ptr + ((n * C + c) * H + ih) * W * D + iw * D + id_,
                              mask=valid, other=float('-inf'))
                acc = tl.maximum(acc, tl.full([1], val, dtype=tl.float32))

    tl.store(out_ptr + ((n * C + c) * oH + oh) * oW * oD + ow * oD + od, tl.max(acc))


@triton.jit
def _cat_kernel(
    pool_ptr, out_ptr,
    N, C, oH, oW, oD,
    cat_dim,
    BLOCK: tl.constexpr,
):
    total = N * C * oH * oW * oD
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total

    d = offs % oD
    rem = offs // oD
    w = rem % oW
    rem = rem // oW
    h = rem % oH
    rem = rem // oH
    c = rem % C
    n = rem // C

    val = tl.load(pool_ptr + offs, mask=mask, other=0.0)

    if cat_dim == 0:
        out_idx = (((2 * n) * C + c) * oH + h) * oW * oD + w * oD + d
        tl.store(out_ptr + out_idx, val, mask=mask)
        tl.store(out_ptr + out_idx + (C * oH * oW * oD), val, mask=mask)
    elif cat_dim == 1:
        out_idx = ((n * (2 * C) + 2 * c) * oH + h) * oW * oD + w * oD + d
        tl.store(out_ptr + out_idx, val, mask=mask)
        tl.store(out_ptr + out_idx + (oH * oW * oD), val, mask=mask)
    elif cat_dim == 2:
        out_idx = ((n * C + c) * (2 * oH) + 2 * h) * oW * oD + w * oD + d
        tl.store(out_ptr + out_idx, val, mask=mask)
        tl.store(out_ptr + out_idx + (oW * oD), val, mask=mask)
    elif cat_dim == 3:
        out_idx = ((n * C + c) * oH + h) * (2 * oW) * oD + (2 * w) * oD + d
        tl.store(out_ptr + out_idx, val, mask=mask)
        tl.store(out_ptr + out_idx + oD, val, mask=mask)
    else:
        out_idx = ((n * C + c) * oH + h) * oW * (2 * oD) + w * (2 * oD) + 2 * d
        tl.store(out_ptr + out_idx, val, mask=mask)
        tl.store(out_ptr + out_idx + 1, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, cat_dim):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.cat_dim = cat_dim

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W, D = x.shape
        kH = kW = kD = self.kernel_size
        sH = sW = sD = self.stride
        pH = pW = pD = self.padding
        oH = (H + 2 * pH - kH) // sH + 1
        oW = (W + 2 * pW - kW) // sW + 1
        oD = (D + 2 * pD - kD) // sD + 1

        pool = torch.empty((N, C, oH, oW, oD), device=x.device, dtype=x.dtype)
        grid = (N * C, oH, oW * oD)
        _maxpool3d_kernel[grid](
            x, pool, N, C, H, W, D,
            kH, kW, kD, sH, sW, sD, pH, pW, pD,
            oH, oW, oD,
        )

        out_shape = list(pool.shape)
        out_shape[self.cat_dim] = 2 * out_shape[self.cat_dim]
        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)

        total = N * C * oH * oW * oD
        BLOCK = 1024
        num_blocks = (total + BLOCK - 1) // BLOCK
        _cat_kernel[(num_blocks,)](
            pool, out, N, C, oH, oW, oD, self.cat_dim,
            BLOCK=BLOCK,
        )
        return out
