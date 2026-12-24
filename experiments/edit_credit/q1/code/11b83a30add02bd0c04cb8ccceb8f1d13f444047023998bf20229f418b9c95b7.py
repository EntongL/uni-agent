import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_kernel(X, Y, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    tl.store(Y + offs, tl.log(x), mask=mask)


@triton.jit
def _conv_kernel(
    X, W, B, OUT,
    N, OH, OW,
    C_in, C_out,
    kh, kw,
    ph, pw,
    has_bias,
    num_h_tiles,
    BH: tl.constexpr, BW: tl.constexpr,
    BLOCK_OC: tl.constexpr,
):
    pid_w = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_n = tl.program_id(2)

    w0 = pid_w * BW
    h0 = pid_h * BH

    w_offs = w0 + tl.arange(0, BW)
    h_offs = h0 + tl.arange(0, BH)

    w_mask = w_offs < OW
    h_mask = h_offs < OH
    spatial_mask = h_mask[:, None] & w_mask[None, :]

    for oc in range(0, C_out, BLOCK_OC):
        oc_offs = oc + tl.arange(0, BLOCK_OC)
        oc_mask = oc_offs < C_out

        acc = tl.zeros((BH, BW), dtype=tl.float32)

        for ic in range(C_in):
            for ioh in range(kh):
                for iow in range(kw):
                    ih = h_offs[:, None] + ioh - ph
                    iw = w_offs[None, :] + iow - pw
                    in_mask = (iw >= 0) & (iw < OW) & (ih >= 0) & (ih < OH)
                    x_ptr = X + (pid_n * C_in + ic) * OH * OW + ih * OW + iw
                    x_tile = tl.load(x_ptr, mask=in_mask, other=0.0)
                    # weight for this oc block, ic, ioh, iow: shape [BLOCK_OC]
                    w_ptr = W + oc_offs * (C_in * kh * kw) + ic * (kh * kw) + ioh * kw + iow
                    w_tile = tl.load(w_ptr, mask=oc_mask, other=0.0)
                    # acc[oc, h, w] += w[oc] * x[h, w]  -> do per-oc accumulation
                    # We need a 3D acc but that's too big. Instead loop oc individually.
                    pass

        # The above pass doesn't work for 3D. Let me restructure:
        # Actually let's just do a single oc per inner iteration with 2D acc.
        pass


@triton.jit
def _conv_kernel_v2(
    X, W, B, OUT,
    N, OH, OW,
    C_in, C_out,
    kh, kw,
    ph, pw,
    has_bias,
    BH: tl.constexpr, BW: tl.constexpr,
):
    pid_w = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_n = tl.program_id(2)

    w0 = pid_w * BW
    h0 = pid_h * BH

    w_offs = w0 + tl.arange(0, BW)
    h_offs = h0 + tl.arange(0, BH)

    w_mask = w_offs < OW
    h_mask = h_offs < OH
    spatial_mask = h_mask[:, None] & w_mask[None, :]

    for oc in range(C_out):
        acc = tl.zeros((BH, BW), dtype=tl.float32)

        for ic in range(C_in):
            for ioh in range(kh):
                for iow in range(kw):
                    ih = h_offs[:, None] + ioh - ph
                    iw = w_offs[None, :] + iow - pw
                    in_mask = (iw >= 0) & (iw < OW) & (ih >= 0) & (ih < OH)
                    x_ptr = X + (pid_n * C_in + ic) * OH * OW + ih * OW + iw
                    x_tile = tl.load(x_ptr, mask=in_mask, other=0.0)
                    w_val = tl.load(W + oc * (C_in * kh * kw) + ic * (kh * kw) + ioh * kw + iow)
                    acc += w_val * x_tile

        if has_bias:
            b_val = tl.load(B + oc)
            acc += b_val

        out_ptr = OUT + (pid_n * C_out + oc) * OH * OW + h_offs[:, None] * OW + w_offs[None, :]
        tl.store(out_ptr, acc, mask=spatial_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = tuple(kernel_size)
        self.stride = stride
        self.padding = tuple(padding)
        self.has_bias = bool(bias)
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size,
                                stride=stride, padding=padding, bias=bias)

    def forward(self, x):
        x = x.contiguous()
        n, c_in, h, w = x.shape
        c_out = self.out_channels
        kh, kw = self.kernel_size
        ph, pw = self.padding
        s = self.stride
        out_h = (h + 2 * ph - kh) // s + 1
        out_w = (w + 2 * pw - kw) // s + 1

        log_x = torch.empty_like(x)
        n_elem = x.numel()
        block = 4096
        grid_log = (triton.cdiv(n_elem, block),)
        _log_kernel[grid_log](x, log_x, n_elem, BLOCK=block)

        conv_w = self.conv2d.weight.detach().contiguous()
        conv_b = self.conv2d.bias.detach().contiguous() if self.has_bias else conv_w

        out = torch.empty((n, c_out, out_h, out_w), device=x.device, dtype=torch.float32)

        bh, bw = 32, 32
        grid = (triton.cdiv(out_w, bw), triton.cdiv(out_h, bh), n)
        _conv_kernel_v2[grid](
            log_x, conv_w, conv_b, out,
            n, out_h, out_w,
            c_in, c_out,
            kh, kw,
            ph, pw,
            self.has_bias,
            BH=bh, BW=bw,
        )
        return out
