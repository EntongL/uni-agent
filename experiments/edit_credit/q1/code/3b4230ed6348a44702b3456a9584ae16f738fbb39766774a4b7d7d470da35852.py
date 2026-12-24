import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_avgpool2d_kernel(
    x_ptr,          # input:  (N, C, H, W)
    out_ptr,        # output: (N, C, H//2, W//2)
    N, C, H, W,     # input spatial/channel dims
    H2, W2,         # output spatial dims (H//2, W//2)
    BLK: tl.constexpr,
):
    # Each program handles one output spatial element (oh, ow) for a chunk of (n, c)
    pid = tl.program_id(0)

    # total output spatial elements
    # Layout: index over flattened (N, C, H2, W2)
    # We map pid -> (n, c, oh, ow)
    idx = pid

    ow = idx % W2
    idx2 = idx // W2
    oh = idx2 % H2
    idx3 = idx2 // H2
    c = idx3 % C
    n = idx3 // C

    # base input pointer for this (n, c) at (2*oh, 2*ow)
    base = ((n * C + c) * H + (2 * oh)) * W + (2 * ow)

    # 2x2 window
    x00 = tl.load(x_ptr + base)
    x01 = tl.load(x_ptr + base + 1)
    x10 = tl.load(x_ptr + base + W)
    x11 = tl.load(x_ptr + base + W + 1)

    x00 = tl.maximum(x00, 0.0)
    x01 = tl.maximum(x01, 0.0)
    x10 = tl.maximum(x10, 0.0)
    x11 = tl.maximum(x11, 0.0)

    res = (x00 + x01 + x10 + x11) * 0.25

    out_idx = ((n * C + c) * H2 + oh) * W2 + ow
    tl.store(out_ptr + out_idx, res)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        H2 = H // 2
        W2 = W // 2
        out = torch.empty((N, C, H2, W2), device=x.device, dtype=x.dtype)
        total = N * C * H2 * W2
        _relu_avgpool2d_kernel[(total,)](
            x, out,
            N, C, H, W, H2, W2,
            BLK=1,
        )
        return out
