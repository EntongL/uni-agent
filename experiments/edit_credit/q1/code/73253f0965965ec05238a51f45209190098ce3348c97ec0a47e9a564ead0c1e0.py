import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, tl.log(x), mask=mask)


@triton.jit
def _conv2d_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    n, in_ch, H, W, OH, OW,
    kh, kw, ph, pw, sh, sw,
    OUT_CH,
    BLOCK: tl.constexpr,
    IC: tl.constexpr,
    KSIZE: tl.constexpr,
):
    # Linearize the (OH, OW) spatial grid per image.
    # pid0: spatial tile, pid1: image, pid2: output-channel tile
    pid_s = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_oc = tl.program_id(2)

    total = OH * OW
    base = pid_s * BLOCK
    lin = base + tl.arange(0, BLOCK)
    valid = lin < total
    oh = lin // OW
    ow = lin % OW

    # im2col gather for the current (image, output-channel-tile)
    kh_idx = tl.arange(0, KSIZE)
    kw_idx = tl.arange(0, KSIZE)
    # source spatial positions for each kernel tap (shared across output channels)
    sh0 = (oh * sh) - ph
    sw0 = (ow * sw) - pw
    ky_src = sh0[:, None] + (kh_idx - ph) * sh          # [BLOCK, KSIZE]
    kx_src = sw0[:, None] + (kw_idx - pw) * sw          # [BLOCK, KSIZE]
    valid_h = (ky_src >= 0) & (ky_src < H)
    valid_w = (kx_src >= 0) & (kx_src < W)
    valid_tap = valid_h & valid_w                       # [BLOCK, KSIZE]
    valid_tap = tl.broadcast_to(valid_tap, (BLOCK, KSIZE))

    # weight slice for this oc tile: [KSIZE, IC, BLOCK]
    oc_start = pid_oc * BLOCK
    oc_idx = oc_start + tl.arange(0, BLOCK)
    oc_valid = oc_idx < OUT_CH

    for ic in range(0, IC):
        # gather [BLOCK, KSIZE] input values
        src = x_ptr + ((pid_n * in_ch + ic) * H + ky_src) * W + kx_src
        vals = tl.load(src, mask=valid_tap & valid[:, None], other=0.0)
        # weight [KSIZE, BLOCK]: w[oc, ic, ky, kx]
        woff = (ic * KSIZE + kh_idx[:, None]) * KSIZE + kw_idx[None, :]
        wmat = tl.load(w_ptr + woff)                    # [KSIZE, KSIZE]
        wmat = tl.trans(wmat)                           # [KSIZE, KSIZE]
        # dot over taps: [BLOCK, BLOCK]
        part = tl.dot(vals, wmat)                       # [BLOCK, BLOCK]
        bval = tl.load(b_ptr + oc_idx, mask=oc_valid, other=0.0)
        res = part + bval[None, :]
        tl.store(
            out_ptr + ((pid_n * OUT_CH + oc_idx[None, :]) * OH + oh[:, None]) * OW
            + ow[:, None],
            res,
            mask=valid[:, None] & oc_valid[None, :],
        )


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias):
        super().__init__()
        self.conv2d = nn.Conv2d(
            in_channels, out_channels, kernel_size, stride=stride,
            padding=padding, bias=bias,
        )

    def forward(self, x):
        x = x.contiguous()
        n, in_ch, H, W = x.shape
        out_ch = self.conv2d.out_channels
        kh, kw = self.conv2d.kernel_size
        st = self.conv2d.stride if isinstance(self.conv2d.stride, tuple) else (self.conv2d.stride, self.conv2d.stride)
        pad = self.conv2d.padding if isinstance(self.conv2d.padding, tuple) else (self.conv2d.padding, self.conv2d.padding)
        ph, pw = pad
        sh, sw = st
        OH = (H + 2 * ph - kh) // sh + 1
        OW = (W + 2 * pw - kw) // sw + 1

        logx = torch.empty_like(x)
        n_elements = x.numel()
        log_block = 4096
        _log_kernel[(triton.cdiv(n_elements, log_block),)](x, logx, n_elements, BLOCK=log_block)

        out = torch.empty(n, out_ch, OH, OW, device=x.device, dtype=torch.float32)

        block = 32
        grid = (
            triton.cdiv(OH * OW, block),
            n,
            triton.cdiv(out_ch, block),
        )
        _conv2d_kernel[grid](
            logx, self.conv2d.weight, self.conv2d.bias, out,
            n, in_ch, H, W, OH, OW,
            kh, kw, ph, pw, sh, sw,
            out_ch,
            BLOCK=block, IC=in_ch, KSIZE=kh,
        )
        return out
