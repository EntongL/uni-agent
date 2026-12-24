import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_softplus_kernel(
    X, W, B, Out,
    N, C, H, Wd, OH, OW,
    CIn, COu, KH, KW,
    stride_h, stride_w,
    pad_h, pad_w,
    dil_h, dil_w,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_c = tl.program_id(1)

    # output spatial tile index
    ow = pid % OW
    oh = (pid // OW) % OH
    n = pid // (OW * OH)

    # input top-left corner
    ih0 = oh * stride_h - pad_h
    iw0 = ow * stride_w - pad_w

    acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)

    for c in range(CIn):
        for kh in range(KH):
            for kw in range(KW):
                ih = ih0 + kh * dil_h
                iw = iw0 + kw * dil_w
                h_off = tl.arange(0, BLOCK_H)
                w_off = tl.arange(0, BLOCK_W)
                ih_full = ih + h_off
                iw_full = iw + w_off
                mask = (
                    (ih_full >= 0) & (ih_full < H) &
                    (iw_full >= 0) & (iw_full < Wd)
                )
                # X: [N, C, H, W]
                x_ptr = X + ((n * CIn + c) * H + ih_full[:, None]) * Wd + iw_full[None, :]
                x = tl.load(x_ptr, mask=mask[:, None], other=0.0).to(tl.float32)

                # W: [CO, C, KH, KW]
                w_ptr = W + ((pid_c * CIn + c) * KH + kh) * KW + kw
                w = tl.load(w_ptr).to(tl.float32)

                acc += x * w

    b_ptr = B + pid_c
    b = tl.load(b_ptr).to(tl.float32)
    acc += b

    # softplus: log(1 + exp(x))
    y = tl.math.log1p(tl.math.exp(acc))

    out_ptr = Out + ((n * COu + pid_c) * OH + oh) * OW
    out_ptr = out_ptr + h_off[:, None] * OW + w_off[None, :]
    omask = (h_off < OH) & (w_off < OW)
    tl.store(out_ptr, y.to(Out.dtype.element_ty), mask=omask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        if isinstance(kernel_size, (tuple, list)):
            self.kh, self.kw = kernel_size
        else:
            self.kh = self.kw = kernel_size
        if isinstance(stride, (tuple, list)):
            self.sh, self.sw = stride
        else:
            self.sh = self.sw = stride
        if isinstance(padding, (tuple, list)):
            self.ph, self.pw = padding
        else:
            self.ph = self.pw = padding
        if isinstance(dilation, (tuple, list)):
            self.dh, self.dw = dilation
        else:
            self.dh = self.dw = dilation

        self.weight = nn.Parameter(
            torch.empty(out_channels, in_channels, self.kh, self.kw)
        )
        self.bias = nn.Parameter(torch.empty(out_channels))

        # Initialize like torch's Conv2d default (kaiming uniform).
        k = in_channels * self.kh * self.kw
        bound = (1.0 / k) ** 0.5
        torch.nn.init.uniform_(self.weight, -bound, bound)
        torch.nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        N, C, H, W = x.shape
        OH = (H + 2 * self.ph - self.dh * (self.kh - 1) - 1) // self.sh + 1
        OW = (W + 2 * self.pw - self.dw * (self.kw - 1) - 1) // self.sw + 1

        out = torch.empty(
            (N, self.out_channels, OH, OW), device=x.device, dtype=x.dtype
        )

        BLOCK_H = 32
        BLOCK_W = 32
        grid = (N * OH * OW, self.out_channels)
        _conv2d_softplus_kernel[grid](
            x, self.weight, self.bias, out,
            N, C, H, W, OH, OW,
            C, self.out_channels, self.kh, self.kw,
            self.sh, self.sw,
            self.ph, self.pw,
            self.dh, self.dw,
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
            num_warps=4,
        )
        return out
