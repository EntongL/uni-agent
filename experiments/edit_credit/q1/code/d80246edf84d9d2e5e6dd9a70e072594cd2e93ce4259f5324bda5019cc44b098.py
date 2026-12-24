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
    TILE_H: tl.constexpr,
    TILE_W: tl.constexpr,
):
    # grid dim0 = N * COu (small); persistent strided loop over output tiles
    total_tiles = OH * OW
    pid0 = tl.program_id(0)
    pid_c = pid0 % COu
    n = pid0 // COu

    nprog = tl.num_programs(0)

    h_off = tl.arange(0, TILE_H)
    w_off = tl.arange(0, TILE_W)
    h2 = h_off.reshape(TILE_H, 1)
    w2 = w_off.reshape(1, TILE_W)

    t = pid0
    while t < total_tiles:
        oh = t // OW
        ow = t % OW

        ih0 = oh * stride_h - pad_h
        iw0 = ow * stride_w - pad_w

        acc = tl.zeros((TILE_H, TILE_W), dtype=tl.float32)

        for c in range(CIn):
            for kh in range(KH):
                for kw in range(KW):
                    ih = ih0 + kh * dil_h
                    iw = iw0 + kw * dil_w
                    ih_full = ih + h2
                    iw_full = iw + w2
                    mask = (
                        (ih_full >= 0) & (ih_full < H) &
                        (iw_full >= 0) & (iw_full < Wd)
                    )
                    # X: [N, C, H, W]
                    x_ptr = X + ((n * CIn + c) * H + ih_full) * Wd + iw_full
                    x = tl.load(x_ptr, mask=mask, other=0.0).to(tl.float32)

                    # W: [CO, C, KH, KW]
                    w_ptr = W + ((pid_c * CIn + c) * KH + kh) * KW + kw
                    w = tl.load(w_ptr).to(tl.float32)

                    acc += x * w

        b_ptr = B + pid_c
        b = tl.load(b_ptr).to(tl.float32)
        acc += b

        # softplus: log(1 + exp(x))
        y = tl.math.log(1.0 + tl.math.exp(acc))

        out_ptr = Out + ((n * COu + pid_c) * OH + oh) * OW
        out_ptr = out_ptr + h2 * OW + w2
        omask = (h2 < OH) & (w2 < OW)
        tl.store(out_ptr, y.to(Out.dtype.element_ty), mask=omask)

        t += nprog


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

        TILE_H = 32
        TILE_W = 32
        grid0 = N * self.out_channels
        _conv2d_softplus_kernel[(grid0,)](
            x, self.weight, self.bias, out,
            N, C, H, W, OH, OW,
            C, self.out_channels, self.kh, self.kw,
            self.sh, self.sw,
            self.ph, self.pw,
            self.dh, self.dw,
            TILE_H=TILE_H,
            TILE_W=TILE_W,
            num_warps=4,
        )
        return out
