import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_pad_kernel(
    x_ptr,
    out_ptr,
    N,
    C,
    H,
    W,
    pH,
    pW,
    CW,
    CHW,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    for base in range(pid, N * C * pH, tl.num_programs(0)):
        # decompose base into (n, c, h) -- no negative values, simple chain
        h = base % pH
        tmp = base // pH
        c = tmp % C
        n = tmp // C
        row_base = ((n * C + c) * pH + h) * pW

        cols = tl.arange(0, BLOCK)
        w = cols
        w = tl.multiple_of(w, 1)
        in_w = w - pW
        in_h = h - pH
        inside = (in_w >= 0) & (in_w < W) & (in_h >= 0) & (in_h < H)

        iw = tl.where(inside, in_w, 0)
        ih = tl.where(inside, in_h, 0)
        # input flat index (N, C, H, W)
        x_off = ((n * C + c) * H + ih) * W + iw
        x = tl.load(x_ptr + x_off, mask=inside, other=0.0)
        x = tl.maximum(x, 0.0)
        x = tl.where(inside, x, 0.0)

        out_off = row_base + w
        tl.store(out_ptr + out_off, x, mask=w < pW)


class ModelNew(nn.Module):
    def __init__(self, in_features, padding_size):
        super().__init__()
        self.padding_size = padding_size
        self.in_features = in_features

    def forward(self, x):
        N, C, H, W = x.shape
        p = self.padding_size
        pH = H + 2 * p
        pW = W + 2 * p
        out = torch.empty((N, C, pH, pW), dtype=x.dtype, device=x.device)
        BLOCK = 256
        grid = (256,)
        _relu_pad_kernel[grid](
            x,
            out,
            N,
            C,
            H,
            W,
            pH,
            pW,
            pW,
            pH * pW,
            BLOCK=BLOCK,
        )
        return out
