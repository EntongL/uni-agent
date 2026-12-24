import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nearest_min_kernel(X, Out,
                        N, C, H_in, W_in, H_out, W_out,
                        scale_h, scale_w,
                        BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_h = tl.program_id(2)
    pid_w = tl.program_id(3)

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    # nearest source indices
    src_h = (offs_h.to(tl.float32) * scale_h).to(tl.int32)
    src_w = (offs_w.to(tl.float32) * scale_w).to(tl.int32)
    src_h = tl.minimum(src_h, H_in - 1)
    src_w = tl.minimum(src_w, W_in - 1)

    mask_h = offs_h < H_out
    mask_w = offs_w < W_out
    mask = mask_h[:, None] & mask_w[None, :]

    # base pointer for this n,c
    base = X + (pid_n * C + pid_c).to(tl.int64) * (H_in * W_in)
    # src index 2D: [BLOCK_H, BLOCK_W]
    src_idx = src_h[:, None] * W_in + src_w[None, :]
    vals = tl.load(base + src_idx, mask=mask, other=0.0)

    vals = tl.minimum(vals, 0.5)

    obase = Out + (pid_n * C + pid_c).to(tl.int64) * (H_out * W_out)
    oidx = offs_h[:, None] * W_out + offs_w[None, :]
    tl.store(obase + oidx, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.size = size

    def forward(self, x):
        N, C, H_in, W_in = x.shape
        H_out, W_out = self.size
        x = x.contiguous()

        out = torch.empty((N, C, H_out, W_out), device=x.device, dtype=x.dtype)

        scale_h = H_in / H_out
        scale_w = W_in / W_out

        BLOCK_H = 8
        BLOCK_W = 8

        grid = (N, C, triton.cdiv(H_out, BLOCK_H), triton.cdiv(W_out, BLOCK_W))
        _nearest_min_kernel[grid](
            x, out,
            N, C, H_in, W_in, H_out, W_out,
            scale_h, scale_w,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
