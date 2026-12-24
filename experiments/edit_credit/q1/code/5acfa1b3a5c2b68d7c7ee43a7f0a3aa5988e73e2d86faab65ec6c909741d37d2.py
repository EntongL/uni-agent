import torch
import triton
import triton.language as tl


@triton.jit
def _maxavg_pool_kernel(x_ptr, out_ptr, N, C, H, W,
                        BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    # Each program handles one (n, c) plane.
    # Input: N x C x H x W, H=32, W=32
    # max_pool2d kernel=2 stride=2 -> H/2 x W/2 = 16 x 16
    # avg_pool2d kernel=2 stride=2 -> H/4 x W/4 = 8 x 8
    n = tl.program_id(0)
    c = tl.program_id(1)

    # Output is 8x8, so we process it in one block
    # out_h in [0, 8), out_w in [0, 8)
    # avg_pool output[i,j] = mean of max_pool[2i:2i+2, 2j:2j+2]
    # max_pool[p,q] = max of x[2p:2p+2, 2q:2q+2]
    # So out[i,j] = mean of max_pool over 2x2 block of max_pool
    # which is mean of 4 max values, each max of 4 input values
    # = mean of 16 input values in x[4i:4i+4, 4j:4j+4]
    # Wait, that's only true if the two pools align perfectly.
    # max_pool: mp[p,q] = max(x[2p:2p+2, 2q:2q+2])
    # avg_pool: ap[i,j] = (mp[2i,2j] + mp[2i+1,2j] + mp[2i,2j+1] + mp[2i+1,2j+1]) / 4
    # This is NOT the same as mean of x[4i:4i+4, 4j:4j+4]
    # because each mp element is a max, not a value.

    # So we need to compute max_pool first, then avg_pool.
    # max_pool output is 16x16, avg_pool output is 8x8.

    # Load the full input plane: H x W = 32 x 32
    # Compute max_pool: 16 x 16
    # Then compute avg_pool: 8 x 8

    # Load input as 32x32 block
    h_idx = tl.arange(0, 32)
    w_idx = tl.arange(0, 32)
    x_block = tl.load(x_ptr + (n * C + c) * H * W + h_idx[:, None] * W + w_idx[None, :])

    # Reshape to 16x2x2 for max_pool
    # x_block is 32x32, we want to compute max over 2x2 blocks
    # Reshape to (16, 2, 16, 2) then max over axes 1 and 3
    x_reshaped = tl.reshape(x_block, (16, 2, 16, 2))
    max_pool = tl.max(tl.max(x_reshaped, axis=1), axis=2)  # 16x16

    # Now avg_pool: 16x16 -> 8x8
    # Reshape to (8, 2, 8, 2) then mean over axes 1 and 3
    mp_reshaped = tl.reshape(max_pool, (8, 2, 8, 2))
    avg_pool = tl.mean(tl.mean(mp_reshaped, axis=1), axis=2)  # 8x8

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
