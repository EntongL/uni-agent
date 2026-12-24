import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_reduce_kernel(
    x_ptr, out_ptr,
    W: tl.constexpr, D: tl.constexpr,
    threshold: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    # x: (R, D, W); out: (R, D)
    # out[r, d] = 1.0 if all x[r, d, w] > threshold else 0.0
    r = tl.program_id(0)
    d = tl.program_id(1)
    base = x_ptr + (r * D + d) * W
    all_ok = 1.0
    for w0 in range(0, W, BLOCK_W):
        offs_w = w0 + tl.arange(0, BLOCK_W)
        mask = offs_w < W
        vals = tl.load(base + offs_w, mask=mask, other=float('-inf'))
        ok = tl.min(tl.where(vals > threshold, 1.0, 0.0))
        all_ok = all_ok * ok
    tl.store(out_ptr + r * D + d, all_ok)


@triton.jit
def _argmax_kernel(
    inter_ptr, out_ptr,
    R: tl.constexpr, D: tl.constexpr, W: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    # inter: (R, D); out: (R, W)
    # out[r, w] = argmax over d of inter[r, d]  (first max, matches torch.argmax)
    r = tl.program_id(0)
    offs_d = tl.arange(0, D)
    vals = tl.load(inter_ptr + r * D + offs_d)
    max_val = tl.max(vals)
    idx = tl.min(tl.where(vals == max_val, offs_d, D))
    for w0 in range(0, W, BLOCK_W):
        offs_w = w0 + tl.arange(0, BLOCK_W)
        mask = offs_w < W
        tl.store(out_ptr + r * W + offs_w, idx, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, threshold_value, argmax_dim):
        super().__init__()
        self.threshold_value = threshold_value
        self.argmax_dim = argmax_dim

    def forward(self, x):
        D = x.shape[1]
        W = x.numel() // (x.shape[0] * D)
        R = x.shape[0]
        dev = x.device
        inter = torch.empty((R, D), dtype=torch.float32, device=dev)
        out = torch.empty((R, W), dtype=torch.int64, device=dev)

        _all_reduce_kernel[(R, D)](
            x, inter,
            W=W, D=D,
            threshold=self.threshold_value,
            BLOCK_W=256,
            num_warps=4,
        )
        _argmax_kernel[(R,)](
            inter, out,
            R=R, D=D, W=W,
            BLOCK_W=256,
            num_warps=4,
        )
        return out
