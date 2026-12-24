import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avgpool2d_hardsigmoid_kernel(
    x_ptr, out_ptr,
    N, C, H, W, OH, OW,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    n = tl.program_id(0)
    c = tl.program_id(1)
    oc = tl.program_id(2)
    oh = oc // OW
    ow = oc % OW

    h_start = (oh * H) // OH
    h_end = ((oh + 1) * H) // OH
    w_start = (ow * W) // OW
    w_end = ((ow + 1) * W) // OW

    h_len = h_end - h_start
    w_len = w_end - w_start

    acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
    for h0 in range(0, h_len, BLOCK_H):
        for w0 in range(0, w_len, BLOCK_W):
            h_off = h0 + tl.arange(0, BLOCK_H)
            w_off = w0 + tl.arange(0, BLOCK_W)
            h_mask = h_off < h_len
            w_mask = w_off < w_len
            mask = h_mask[:, None] & w_mask[None, :]
            ptr = x_ptr + (n * C + c) * H * W + (h_start + h_off)[:, None] * W + (w_start + w_off)[None, :]
            val = tl.load(ptr, mask=mask, other=0.0)
            acc += val
    total = tl.sum(acc)
    count = h_len * w_len
    result = total / count
    result = tl.minimum(tl.maximum(result / 6.0 + 0.5, 0.0), 1.0)

    out_off = ((n * C + c) * OH + oh) * OW + ow
    tl.store(out_ptr + out_off, result)


def _next_pow2(v):
    p = 1
    while p < v:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.kernel_size = kernel_size

    def forward(self, x):
        N, C, H, W = x.shape
        OH, OW = self.kernel_size
        out = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)
        h_len_max = (H + OH - 1) // OH
        w_len_max = (W + OW - 1) // OW
        BLOCK_H = _next_pow2(h_len_max)
        BLOCK_W = _next_pow2(w_len_max)
        grid = (N, C, OH * OW)
        _adaptive_avgpool2d_hardsigmoid_kernel[grid](
            x, out, N, C, H, W, OH, OW,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
