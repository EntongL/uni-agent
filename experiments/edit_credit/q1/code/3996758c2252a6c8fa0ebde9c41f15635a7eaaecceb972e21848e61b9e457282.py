import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardsigmoid_mean_kernel(x_ptr, out_ptr,
                             C, H, W,
                             BLOCK_H: tl.constexpr,
                             BLOCK_W: tl.constexpr):
    # Each program handles one (batch, channel) plane and averages over (H, W).
    pid = tl.program_id(0)
    c = pid % C
    b = pid // C

    base = x_ptr + (b * C + c) * (H * W)

    offs_h = tl.arange(0, BLOCK_H)
    offs_w = tl.arange(0, BLOCK_W)
    mask = (offs_h[:, None] < H) & (offs_w[None, :] < W)

    total = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
    for h0 in tl.range(0, H, BLOCK_H):
        for w0 in tl.range(0, W, BLOCK_W):
            offs = (h0 + offs_h)[:, None] * W + (w0 + offs_w)[None, :]
            val = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
            # hardsigmoid: clamp(x/6 + 0.5) to [0, 1]
            hs = tl.clamp(val * (1.0 / 6.0) + 0.5, 0.0, 1.0)
            total += hs

    denom = H * W
    mean = tl.sum(total) / denom

    out = out_ptr + pid
    tl.store(out, mean)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty((B, C), dtype=x.dtype, device=x.device)
        BLOCK_H = 16
        BLOCK_W = 16
        grid = (B * C,)
        _hardsigmoid_mean_kernel[grid](x, out, C, H, W,
                                       BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return out
