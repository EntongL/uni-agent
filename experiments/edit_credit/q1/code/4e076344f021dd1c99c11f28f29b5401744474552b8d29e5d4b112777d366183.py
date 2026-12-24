import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_sigmoid_kernel(x_ptr, y_ptr,
                        B, C, H, W,
                        nBC, nT,
                        TILE: tl.constexpr):
    # For each (b, c, s): max over the H dim=1 rows then sigmoid, written into
    # a contiguous (B, C, H, W) buffer y[b, c, h, s] = sig.
    start = tl.program_id(0)
    npg = tl.num_programs(0)
    off = tl.arange(0, TILE)

    for i in range(start, nBC * nT, npg):
        bc = i // nT
        t = i % nT
        b = bc // C
        c = bc % C

        s = t * TILE + off
        in_bounds = s < W
        base = (b * C + c) * W
        row0 = tl.where(in_bounds, base + s, 0)

        vals = tl.load(x_ptr + row0, mask=in_bounds, other=float('-inf'))
        for h in range(1, H):
            v = tl.load(x_ptr + h * C * W + row0, mask=in_bounds, other=float('-inf'))
            vals = tl.maximum(vals, v)

        sig = tl.sigmoid(vals)
        ybase = (b * C + c) * H * W + s
        for h in range(H):
            tl.store(y_ptr + h * W + ybase, sig, mask=in_bounds)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.contiguous()
        y = torch.empty((B, C, H, W), dtype=x.dtype, device=x.device)
        TILE = 128
        nT = triton.cdiv(W, TILE)
        nBC = B * C
        _max_sigmoid_kernel[(256,)](x, y, B, C, H, W, nBC, nT, TILE=TILE)
        # 4D tensor matching the framework output rank; numel = B*C*H*W.
        return y.view(B, C, H, W)
