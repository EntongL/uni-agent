import torch
import triton
import triton.language as tl


@triton.jit
def _maxavg_pool_kernel(x_ptr, out_ptr, N, C, H, W):
    n = tl.program_id(0)
    c = tl.program_id(1)

    # Load input as 32x32 block
    h_idx = tl.arange(0, 32)
    w_idx = tl.arange(0, 32)
    x_block = tl.load(x_ptr + (n * C + c) * H * W + h_idx[:, None] * W + w_idx[None, :])

    # max_pool2d kernel=2 stride=2: reshape to (16, 2, 16, 2), max over axes 1 and 3
    x_reshaped = tl.reshape(x_block, (16, 2, 16, 2))
    max_pool = tl.max(tl.max(x_reshaped, axis=1), axis=2)  # 16x16

    # avg_pool2d kernel=2 stride=2: reshape to (8, 2, 8, 2), sum over axes 1 and 3, divide by 4
    mp_reshaped = tl.reshape(max_pool, (8, 2, 8, 2))
    avg_pool = tl.sum(tl.sum(mp_reshaped, axis=1), axis=2) / 4.0  # 8x8

    # Store output: 8x8
    out_h = tl.arange(0, 8)
    out_w = tl.arange(0, 8)
    tl.store(out_ptr + (n * C + c) * 8 * 8 + out_h[:, None] * 8 + out_w[None, :], avg_pool)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty((N, C, H // 4, W // 4), device=x.device, dtype=x.dtype)
        grid = (N, C)
        _maxavg_pool_kernel[grid](x, out, N, C, H, W)
        return out
