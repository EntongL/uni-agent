import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _diag_kernel(
    x_ptr, out_ptr,
    B, C, H, W, OC,
    stride_xb, stride_xc,
    n_out,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
    OCBLK: tl.constexpr,
):
    # Diagnostic: out[b, oc, oh, ow] = sum of x[b, ic, oh, ow] over ic for each oc.
    # No weight, no maxpool -- isolates whether the Triton load/store path is intact.
    b = tl.program_id(0)
    tile = tl.program_id(1)
    pid_oc = tl.program_id(2)

    Wn = W
    h0 = tile * (BLOCK_H * BLOCK_W)
    sh = h0 // Wn
    sw = h0 % Wn

    oc = pid_oc * OCBLK + tl.arange(0, OCBLK)
    oc_mask = oc < OCBLK
    oh = sh + tl.arange(0, BLOCK_H)
    ow = sw + tl.arange(0, BLOCK_W)
    out_mask = (oh < H)[:, None] & (ow < Wn)[None, :]

    acc = tl.zeros((BLOCK_H, BLOCK_W, OCBLK), dtype=tl.float32)
    xb = b * stride_xb
    for ic in tl.static_range(3):
        ih = oh[:, None]
        iw = ow[None, :]
        in_mask = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < Wn)
        xv = tl.load(x_ptr + xb + ic * stride_xc + ih * Wn + iw, mask=in_mask, other=0.0)
        acc += xv[:, :, None] * 1.0[None, None, :]

    optr = (out_ptr + b * stride_xb
            + oh[:, None, None] * Wn
            + ow[None, :, None]
            + oc[None, None, :] * n_out)
    tl.store(optr, acc, mask=out_mask[:, :, None] & oc_mask[None, None, :])


class ModelNew(nn.Module):
    def __init__(self, in_channels, max_pool_kernel_size, max_pool_stride, max_pool_padding, out_channels):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.ks = max_pool_kernel_size
        self.stride = max_pool_stride
        self.pad = max_pool_padding
        torch.manual_seed(42)
        self.conv_weight = nn.Parameter(torch.empty(out_channels, in_channels, 3, 3))
        nn.init.kaiming_uniform_(self.conv_weight, a=5 ** 0.5)

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty(B, self.out_channels, H, W, device=x.device, dtype=torch.float32)
        n_out = H * W
        BLOCK_H = 8
        BLOCK_W = 8
        n_tiles = triton.cdiv(n_out, BLOCK_H * BLOCK_W)
        num_oc_blocks = triton.cdiv(self.out_channels, 16)
        grid = (B, n_tiles, num_oc_blocks)
        _diag_kernel[grid](
            x, out,
            B, C, H, W, self.out_channels,
            C * n_out, n_out,
            n_out,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W, OCBLK=16,
            num_warps=4,
        )
        return out
