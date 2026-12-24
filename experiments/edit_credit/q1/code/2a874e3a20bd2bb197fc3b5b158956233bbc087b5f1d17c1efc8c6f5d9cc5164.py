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
    BLOCK: tl.constexpr,
):
    n = tl.program_id(0)
    c = tl.program_id(1)
    oh = tl.program_id(2)
    ow = tl.program_id(3)
    od = tl.program_id(4)

    # input spatial coords for this output element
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
                acc = tl.maximum(acc, val)

    out_ptr + ((n * C + c) * oH + oh) * oW * oD + ow * oD + od
    tl.store(out_ptr + ((n * C + c) * oH + oh) * oW * oD + ow * oD + od, acc)


@triton.jit
def _cat_kernel(
    pool_ptr, out_ptr,
    N, C, oH, oW, oD,
    cat_dim,
    BLOCK: tl.constexpr,
):
    # pool shape: [N, C, oH, oW, oD]
    # out shape: cat along cat_dim of (pool, pool)
    # total elements
    total = N * C * oH * oW * oD
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total

    # decompose flat index into (n, c, h, w, d)
    d = offs % oD
    rem = offs // oD
    w = rem % oW
    rem = rem // oW
    h = rem % oH
    rem = rem // oH
    c = rem % C
    n = rem // C

    src = pool_ptr + offs
    val = tl.load(src, mask=mask, other=0.0)

    # compute output flat index for cat
    if cat_dim == 0:
        # out shape [2N, C, oH, oW, oD]; first half = pool, second half = pool
        out_n = 2 * n
        out_idx = ((out_n * C + c) * oH + h) * oW * oD + w * oD + d
        tl.store(out_ptr + out_idx, val, mask=mask)
        tl.store(out_ptr + out_idx + (C * oH * oW * oD), val, mask=mask)
    elif cat_dim == 1:
        # out shape [N, 2C, oH, oW, oD]
        out_c = 2 * c
        out_idx = ((n * (2 * C) + out_c) * oH + h) * oW * oD + w * oD + d
        tl.store(out_ptr + out_idx, val, mask=mask)
        tl.store(out_ptr + out_idx + (oH * oW * oD), val, mask=mask)
    elif cat_dim == 2:
        # out shape [N, C, 2oH, oW, oD]
        out_h = 2 * h
        out_idx = ((n * C + c) * (2 * oH) + out_h) * oW * oD + w * oD + d
        tl.store(out_ptr + out_idx, val, mask=mask)
        tl.store(out_ptr + out_idx + (oW * oD), val, mask=mask)
    elif cat_dim == 3:
        # out shape [N, C, oH, 2oW, oD]
        out_w = 2 * w
        out_idx = ((n * C + c) * oH + h) * (2 * oW) * oD + out_w * oD + d
        tl.store(out_ptr + out_idx, val, mask=mask)
        tl.store(out_ptr + out_idx + oD, val, mask=mask)
    else:
        # cat_dim == 4: out shape [N, C, oH, oW, 2oD]
        out_d = 2 * d
        out_idx = ((n * C + c) * oH + h) * oW * oD + w * (2 * oD) + out_d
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
        grid = (N, C, oH, oW, oD)
        _maxpool3d_kernel[grid](
            x, pool, N, C, H, W, D,
            kH, kW, kD, sH, sW, sD, pH, pW, pD,
            oH, oW, oD,
            BLOCK=1,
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
