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
    total,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total

    od = offs % oD
    rem = offs // oD
    ow = rem % oW
    rem = rem // oW
    oh = rem % oH
    rem = rem // oH
    c = rem % C
    n = rem // C

    ih0 = oh * sH - pH
    iw0 = ow * sW - pW
    id0 = od * sD - pD

    acc = tl.full([BLOCK], float('-inf'), dtype=tl.float32)
    for kh in tl.range(0, kH):
        for kw in tl.range(0, kW):
            for kd in tl.range(0, kD):
                ih = ih0 + kh
                iw = iw0 + kw
                id_ = id0 + kd
                valid = mask & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W) & (id_ >= 0) & (id_ < D)
                ptr = x_ptr + ((n * C + c) * H + ih) * W * D + iw * D + id_
                val = tl.load(ptr, mask=valid, other=float('-inf'))
                acc = tl.maximum(acc, val)

    out_offs = (n * C + c) * oH * oW * oD + oh * oW * oD + ow * oD + od
    tl.store(out_ptr + out_offs, acc, mask=mask)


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
        # out [2N, C, oH, oW, oD]; first copy n, second copy n + N
        out_idx = ((n * C + c) * oH + h) * oW * oD + w * oD + d
        tl.store(out_ptr + out_idx, val, mask=mask)
        tl.store(out_ptr + out_idx + (N * C * oH * oW * oD), val, mask=mask)
    elif cat_dim == 1:
        # out [N, 2C, oH, oW, oD]; first copy c, second copy c + C
        out_idx = ((n * (2 * C) + c) * oH + h) * oW * oD + w * oD + d
        tl.store(out_ptr + out_idx, val, mask=mask)
        tl.store(out_ptr + out_idx + (C * oH * oW * oD), val, mask=mask)
    elif cat_dim == 2:
        # out [N, C, 2oH, oW, oD]; first copy h, second copy h + oH
        out_idx = ((n * C + c) * (2 * oH) + h) * oW * oD + w * oD + d
        tl.store(out_ptr + out_idx, val, mask=mask)
        tl.store(out_ptr + out_idx + (oH * oW * oD), val, mask=mask)
    elif cat_dim == 3:
        # out [N, C, oH, 2oW, oD]; first copy w, second copy w + oW
        out_idx = ((n * C + c) * oH + h) * (2 * oW) * oD + w * oD + d
        tl.store(out_ptr + out_idx, val, mask=mask)
        tl.store(out_ptr + out_idx + (oW * oD), val, mask=mask)
    else:
        # out [N, C, oH, oW, 2oD]; first copy d, second copy d + oD
        out_idx = ((n * C + c) * oH + h) * oW * (2 * oD) + w * (2 * oD) + d
        tl.store(out_ptr + out_idx, val, mask=mask)
        tl.store(out_ptr + out_idx + oD, val, mask=mask)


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
        total = N * C * oH * oW * oD
        BLOCK = 256
        num_blocks = (total + BLOCK - 1) // BLOCK
        _maxpool3d_kernel[(num_blocks,)](
            x, pool, N, C, H, W, D,
            kH, kW, kD, sH, sW, sD, pH, pW, pD,
            oH, oW, oD, total,
            BLOCK=BLOCK,
        )

        out_shape = list(pool.shape)
        out_shape[self.cat_dim] = 2 * out_shape[self.cat_dim]
        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)

        BLOCK2 = 1024
        num_blocks2 = (total + BLOCK2 - 1) // BLOCK2
        _cat_kernel[(num_blocks2,)](
            pool, out, N, C, oH, oW, oD, self.cat_dim,
            BLOCK=BLOCK2,
        )
        return out
