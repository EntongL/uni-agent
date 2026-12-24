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
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    # one program handles a single row of the padded output: (n, c, h)
    h = pid % pH
    tmp = pid // pH
    c = tmp % C
    n = tmp // C

    cols = tl.arange(0, BLOCK)
    w = cols
    in_w = w - pW
    in_h = h - pH
    inside = (in_w >= 0) & (in_w < W) & (in_h >= 0) & (in_h < H)

    iw = tl.where(inside, in_w, 0)
    ih = tl.where(inside, in_h, 0)
    x_off = ((n * C + c) * H + ih) * W + iw
    x = tl.load(x_ptr + x_off, mask=inside, other=0.0)
    x = tl.maximum(x, 0.0)
    x = tl.where(inside, x, 0.0)

    out_off = ((n * C + c) * pH + h) * pW + w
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
        grid = (N * C * pH,)
        _relu_pad_kernel[grid](
            x,
            out,
            N,
            C,
            H,
            W,
            pH,
            pW,
            BLOCK=BLOCK,
        )
        return out
