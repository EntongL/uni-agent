import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_unfold_kernel(X, Out,
                        shift,
                        C, H, W,
                        K,  # kernel size (square)
                        BLOCK_K: tl.constexpr,
                        BLOCK_T: tl.constexpr):
    pid_c = tl.program_id(0)
    pid_r = tl.program_id(1)

    out_h = H - K + 1
    out_w = W - K + 1

    # per-(channel, spatial) output index in [0, C*H*W)
    base = pid_c * H * W + pid_r * W + tl.arange(0, BLOCK_T)
    out_off = base + tl.arange(0, BLOCK_K)[:, None] * (H * W)
    # out_off: [BLOCK_K, BLOCK_T]

    # per-element (k, t) -> (i, j, out_h, out_w)
    # out_w = t mod out_w, out_h = t div out_w
    t = pid_r * W + tl.arange(0, BLOCK_T)[None, :]
    out_w = t % out_w
    out_h = t // out_w
    i = tl.arange(0, BLOCK_K)[:, None] // K
    j = tl.arange(0, BLOCK_K)[:, None] % K

    src_h = (out_h + i + shift) % H
    src_w = (out_w + j + shift) % W

    src_off = pid_c * H * W + src_h * W + src_w

    valid = (tl.arange(0, BLOCK_T)[None, :] < H * W) & (tl.arange(0, BLOCK_K)[:, None] < K * K)
    x = tl.load(X + src_off, mask=valid, other=0.0)
    tl.store(Out + out_off, x, mask=valid)


class ModelNew(nn.Module):
    def __init__(self, shift_amount, batch_size, input_channels, kernel_size, height, width):
        super().__init__()
        self.shift_amount = shift_amount
        self.batch_size = batch_size
        self.input_channels = input_channels
        self.kernel_size = kernel_size
        self.height = height
        self.width = width

    def forward(self, x):
        B, C, H, W = x.shape
        K = self.kernel_size[0]
        shift = self.shift_amount
        out = torch.empty((B, C * K * K, H - K + 1, W - K + 1), device=x.device, dtype=x.dtype)

        BLOCK_K = triton.next_power_of_2(K * K)
        BLOCK_T = triton.next_power_of_2(H * W)

        grid = (C, H * W)
        _roll_unfold_kernel[grid](x, out, shift, C, H, W, K,
                                  BLOCK_K=BLOCK_K, BLOCK_T=BLOCK_T)
        return out.flatten(1, 3)
