import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _deconv_relu_pool_kernel(
    X,          # [N, C_in, H, W]
    Wt,         # [C_out, C_in, KH, KW]
    B,          # [C_out]
    OUT,        # [N, C_out, POOL_H, POOL_W]
    N, C_in, H, W, C_out, KH, KW, stride, padding,
    H_out, W_out,
    POOL_W, POOL_H,
    BLOCK_CO: tl.constexpr,   # output channels handled per program
):
    pid_n = tl.program_id(0)
    pid_co = tl.program_id(2)

    offs_co = pid_co * BLOCK_CO + tl.arange(0, BLOCK_CO)
    co_mask = offs_co < C_out

    # per-(ci,kh,kw) weight, shape [CO,1,1]
    wt_base = Wt + offs_co[:, None, None] * (C_in * KH * KW)

    total = POOL_H * POOL_W
    for it in range(0, total):
        ph = it // POOL_W
        pw = it % POOL_W
        base_h = ph * 2
        base_w = pw * 2

        # output pixels in the 2x2 pool block: (h, w) = (base_h+dh, base_w+dw)
        h_idx = base_h + tl.arange(0, 2)[:, None]   # [2,1]
        w_idx = base_w + tl.arange(0, 2)[None, :]   # [1,2]
        h_w = h_idx + w_idx                          # [2,2]
        h_valid = (h_idx >= 0) & (h_idx < H_out)    # [2,1]
        w_valid = (w_idx >= 0) & (w_idx < W_out)    # [1,2]
        pix_valid = h_valid & w_valid                # [2,2]

        acc = tl.zeros((BLOCK_CO, 2, 2), dtype=tl.float32)

        for ci in range(0, C_in):
            for kh in range(0, KH):
                for kw in range(0, KW):
                    # Transposed conv: output h = ih*stride + kh - padding.
                    # An output pixel (h,w) is fed by input (ih,iw) only when
                    # (h + padding - kh) == ih*stride (and the w analogue).  When
                    # that divisibility holds the input coordinate is the exact
                    # integer quotient, so compute it with real division and let
                    # the divisibility predicate (not a floor-div) gate validity.
                    nh = h_w + padding - kh   # [2,2]
                    nw = h_w + padding - kw   # [2,2]
                    ih = nh / stride         # exact integer value when divisible
                    iw = nw / stride
                    stride_ok_h = (nh == ih * stride)
                    stride_ok_w = (nw == iw * stride)
                    in_valid = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
                    valid = in_valid & stride_ok_h & stride_ok_w & pix_valid

                    # weight w[co, ci, kh, kw]
                    wptr = wt_base + ci * (KH * KW) + kh * KW + kw
                    wval = tl.load(wptr, mask=co_mask[:, None, None], other=0.0)  # [CO,1,1]

                    # input x[n, ci, ih, iw]
                    xptr = X + (pid_n * C_in + ci) * (H * W) + ih * W + iw
                    xval = tl.load(xptr, mask=valid, other=0.0)  # [2,2]

                    acc += wval * xval[None, :, :]

        # bias
        bval = tl.load(B + offs_co, mask=co_mask, other=0.0)  # [CO]
        acc += bval[:, None, None]

        # relu then max over the 2x2 block (reduce w then h; tuple axis unsupported)
        acc = tl.maximum(acc, 0.0)
        acc_w = tl.max(acc, axis=2)    # [CO,2]
        out_val = tl.max(acc_w, axis=1)  # [CO]

        out_ptr = OUT + ((pid_n * C_out + offs_co) * POOL_H + ph) * POOL_W + pw
        tl.store(out_ptr, out_val, mask=co_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias):
        super().__init__()
        self.deconv = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, output_padding=output_padding,
            bias=bias,
        )
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.bias = bias

    def forward(self, x):
        N, C_in, H, W = x.shape
        C_out = self.out_channels
        KH = KW = self.kernel_size
        stride = self.stride
        padding = self.padding

        H_out = (H - 1) * stride - 2 * padding + self.output_padding + KH
        W_out = (W - 1) * stride - 2 * padding + self.output_padding + KW
        POOL_W = W_out // 2
        POOL_H = H_out // 2

        x = x.contiguous()
        wt = self.deconv.weight.contiguous()
        if self.deconv.bias is not None:
            b = self.deconv.bias.contiguous()
        else:
            b = torch.zeros(C_out, dtype=x.dtype, device=x.device)

        out = torch.empty((N, C_out, POOL_H, POOL_W), dtype=x.dtype, device=x.device)

        # fixed 256-program grid (N=128, hw=1, co=2) to stay under coreDim 65535.
        # Each program owns a contiguous block of BLOCK_CO output channels, and we
        # launch enough channel blocks to cover all C_out channels exactly once.
        BLOCK_CO = 8
        n_blocks = (C_out + BLOCK_CO - 1) // BLOCK_CO
        grid = (N, 1, n_blocks)
        _deconv_relu_pool_kernel[grid](
            x, wt, b, out,
            N, C_in, H, W, C_out, KH, KW, stride, padding,
            H_out, W_out,
            POOL_W, POOL_H,
            BLOCK_CO=BLOCK_CO,
        )
        return out
