import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_argmax_kernel(
    x_ptr, out_ptr,
    H: tl.constexpr, W: tl.constexpr,
    D: tl.constexpr,
    threshold: tl.constexpr,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    # x shape: (batch, D, H, W); out shape: (batch, D)
    # out[b, d] = 1.0 if all x[b,d,h,w] > threshold else 0.0
    b = tl.program_id(0)
    d = tl.program_id(1)

    base = x_ptr + ((b * D + d) * H) * W
    all_ok = 1.0
    for h0 in range(0, H, BLOCK_H):
        offs_h = h0 + tl.arange(0, BLOCK_H)
        offs_w = tl.arange(0, BLOCK_W)
        mask = (offs_h[:, None] < H) & (offs_w[None, :] < W)
        plane = tl.load(base + offs_h[:, None] * W + offs_w[None, :],
                        mask=mask, other=float('-inf'))
        ok = tl.min(tl.where(plane > threshold, 1.0, 0.0))
        all_ok = all_ok * ok

    tl.store(out_ptr + b * D + d, all_ok)


@triton.jit
def _argmax_over_d_kernel(
    x_ptr, out_ptr,
    D: tl.constexpr,
):
    b = tl.program_id(0)
    offs_d = tl.arange(0, D)
    vals = tl.load(x_ptr + b * D + offs_d)
    max_val = tl.max(vals)
    is_max = (vals == max_val)
    idx = tl.min(tl.where(is_max, offs_d, D))
    tl.store(out_ptr + b, idx)


class ModelNew(nn.Module):
    def __init__(self, input_dim, threshold_value, argmax_dim):
        super().__init__()
        self.threshold_value = threshold_value
        self.argmax_dim = argmax_dim

    def forward(self, x):
        batch, D, H, W = x.shape
        dev = x.device
        inter = torch.empty((batch, D), dtype=torch.float32, device=dev)
        out = torch.empty((batch,), dtype=torch.int64, device=dev)

        BLOCK_W = 32
        BLOCK_H = 32

        _all_argmax_kernel[(batch, D)](
            x, inter,
            H=H, W=W, D=D,
            threshold=self.threshold_value,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        _argmax_over_d_kernel[(batch,)](
            inter, out,
            D=D,
        )
        return out
