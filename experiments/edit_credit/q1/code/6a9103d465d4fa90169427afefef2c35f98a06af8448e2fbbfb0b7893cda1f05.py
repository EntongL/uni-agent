import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool_isinf_kernel(
    x_ptr, out_ptr,
    B, C, H, W, OH, OW,
    SH, SW,
    KH: tl.constexpr, KW: tl.constexpr,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    # 2D max-pool over a spatial tile, then isinf -> float (0.0/1.0).
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    bc = tl.program_id(2)
    b = bc // C
    c = bc % C

    oh = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    ow = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    oh_mask = oh < OH
    ow_mask = ow < OW
    mask2d = oh_mask[:, None] & ow_mask[None, :]

    base = (b * C + c) * H * W

    acc = tl.full((BLOCK_H, BLOCK_W), float("-inf"), dtype=tl.float32)
    for kh in tl.static_range(KH):
        for kw in tl.static_range(KW):
            ih = oh * SH + kh
            iw = ow * SW + kw
            src_mask = mask2d & (ih < H) & (iw < W)
            ptrs = x_ptr + (base + ih[:, None] * W + iw[None, :])
            vals = tl.load(ptrs, mask=src_mask, other=float("-inf"))
            acc = tl.maximum(acc, vals)

    isinf = (tl.abs(acc) == float("inf")).to(tl.float32)
    out_base = (b * C + c) * OH * OW
    out_ptrs = out_ptr + (out_base + oh[:, None] * OW + ow[None, :])
    tl.store(out_ptrs, isinf, mask=mask2d)


@triton.jit
def _conv2d_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    B, C, H, W, OC, OH, OW,
    K: tl.constexpr, PAD: tl.constexpr,
    BLOCK_OC: tl.constexpr, BLOCK_OW: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    # 3x3 conv, zero padding, fp32. Grid: (ow-tile, oh-tile, b*oc-tile).
    pid_ow = tl.program_id(0)
    pid_oh = tl.program_id(1)
    bo = tl.program_id(2)
    n = bo // (OC // BLOCK_OC)
    pid_oc = bo % (OC // BLOCK_OC)

    oc = pid_oc * BLOCK_OC + tl.arange(0, BLOCK_OC)
    oh = pid_oh * BLOCK_OW + tl.arange(0, BLOCK_OW)
    ow = pid_ow * BLOCK_OW + tl.arange(0, BLOCK_OW)

    oc_mask = oc < OC
    oh_mask = oh < OH
    ow_mask = ow < OW
    omask = oc_mask[:, None] & oh_mask[None, :] & ow_mask[None, None]

    acc = tl.zeros((BLOCK_OC, BLOCK_OW, BLOCK_OW), dtype=tl.float32)
    for kc in tl.static_range(K):
        for kr in tl.static_range(K):
            for ks in tl.static_range(K):
                ir = oh[None, :] + kr - PAD
                ic = ow[None, :] + ks - PAD
                src_mask = (ir >= 0) & (ir < H) & (ic >= 0) & (ic < W)

                for cb in tl.static_range(0, C, BLOCK_C):
                    c = cb + tl.arange(0, BLOCK_C)
                    c_mask = c < C
                    x_ptrs = x_ptr + ((n * C + c)[:, None, None] * H * W
                                       + ir[None, :, None] * W
                                       + ic[None, None, :])
                    x_tile = tl.load(x_ptrs,
                                     mask=c_mask[:, None, None] & src_mask[None, :, None]
                                     & src_mask[None, None, :],
                                     other=0.0)
                    w_ptrs = w_ptr + oc[:, None] * C + c[None, :]
                    w_tile = tl.load(w_ptrs, mask=oc_mask[:, None] & c_mask[None, :], other=0.0)
                    acc += tl.sum(x_tile[None, :, :, :] * w_tile[:, :, None, None], axis=1)

    bias = tl.load(b_ptr + oc, mask=oc_mask, other=0.0)
    acc += bias[:, None, None]

    out_ptrs = out_ptr + ((n * OC + oc)[:, None, None] * OH * OW
                          + oh[None, :, None] * OW
                          + ow[None, None, :])
    tl.store(out_ptrs, acc, mask=omask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, max_pool_kernel_size, max_pool_stride, max_pool_padding, out_channels):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kh, self.kw = max_pool_kernel_size
        self.sh, self.sw = max_pool_stride
        self.ph, self.pw = max_pool_padding
        self.pool_k = 3
        self.pool_pad = 1
        self.conv_weight = nn.Parameter(
            torch.empty(out_channels, in_channels, 3, 3, dtype=torch.float32)
        )
        self.conv_bias = nn.Parameter(torch.zeros(out_channels, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.conv_weight, a=5 ** 0.5)
        fan_in = in_channels * 3 * 3
        bound = (1.0 / fan_in) ** 0.5
        nn.init.uniform_(self.conv_bias, -bound, bound)

    def forward(self, x):
        B, C, H, W = x.shape
        ph, pw = self.ph, self.pw
        OH = (H + 2 * ph - self.kh) // self.sh + 1
        OW = (W + 2 * pw - self.kw) // self.sw + 1

        x = x.contiguous()
        pooled = torch.empty((B, C, OH, OW), dtype=x.dtype, device=x.device)

        BLOCK_H = 16
        BLOCK_W = 16
        grid_pool = (triton.cdiv(OH, BLOCK_H), triton.cdiv(OW, BLOCK_W), B * C)
        _maxpool_isinf_kernel[grid_pool](
            x, pooled, B, C, H, W, OH, OW,
            self.sh, self.sw,
            KH=self.kh, KW=self.kw,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
            num_warps=4,
        )

        OC = self.out_channels
        K = self.pool_k
        PAD = self.pool_pad
        out = torch.empty((B, OC, OH, OW), dtype=torch.float32, device=x.device)

        BLOCK_OC = 16
        BLOCK_OW = 16
        BLOCK_C = 16
        grid_conv = (triton.cdiv(OW, BLOCK_OW), triton.cdiv(OH, BLOCK_OW),
                     B * triton.cdiv(OC, BLOCK_OC))
        _conv2d_kernel[grid_conv](
            pooled, self.conv_weight, self.conv_bias, out,
            B, C, OH, OW, OC, OH, OW,
            K=K, PAD=PAD,
            BLOCK_OC=BLOCK_OC, BLOCK_OW=BLOCK_OW,
            BLOCK_C=BLOCK_C,
            num_warps=4,
        )
        return out
