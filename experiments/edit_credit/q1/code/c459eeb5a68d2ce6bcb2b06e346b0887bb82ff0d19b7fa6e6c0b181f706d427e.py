import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_pool_kernel(x_ptr, idx_ptr, out_ptr,
                        B, C, H, W,
                        out_h, out_w,
                        in_h, in_w,
                        out_hw,
                        F: tl.constexpr,
                        BLOCK_W: tl.constexpr):
    pid_bc = tl.program_id(0)
    pid_hw = tl.program_id(1)
    pid_w = tl.program_id(2)

    pid_b = pid_bc // C
    pid_c = pid_bc % C
    pid_h = pid_hw // out_w
    pid_wout = pid_hw % out_w

    w2 = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    f = tl.arange(0, F)[:, None]

    base_x = x_ptr + pid_b * (C * H * W) + pid_c * (H * W)
    base_i = idx_ptr + pid_b * (C * F * W) + pid_c * (F * W)

    idx = tl.load(base_i + f * W + w2)
    val = tl.load(base_x + idx * W + w2)

    out_val = tl.sum(val) / (F * in_h)
    out_ptr[pid_bc * out_hw + pid_hw] = out_val


class ModelNew(nn.Module):
    def __init__(self, num_features, gather_dim, pool_output_size):
        super().__init__()
        self.num_features = num_features
        self.gather_dim = gather_dim
        self.pool_output_size = tuple(pool_output_size)

    def forward(self, x, indices):
        B, C, H, W = x.shape
        F = self.num_features
        out_h, out_w = self.pool_output_size
        in_h = H // out_h
        in_w = W // out_w
        out_hw = out_h * out_w

        out = torch.empty((B, C, out_h, out_w), device=x.device, dtype=x.dtype)

        BLOCK_W = 8
        while BLOCK_W > 1 and in_w % BLOCK_W != 0:
            BLOCK_W //= 2

        grid = (B * C, out_hw, in_w // BLOCK_W)
        _gather_pool_kernel[grid](
            x, indices, out,
            B, C, H, W,
            out_h, out_w,
            in_h, in_w,
            out_hw,
            F=F,
            BLOCK_W=BLOCK_W,
        )
        return out
