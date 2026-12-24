import torch
import triton
import triton.language as tl


@triton.jit
def _maxavg_pool_kernel(x_ptr, out_ptr, N, C, H, W,
                        out_h, out_w,
                        BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    # Each program handles one (n, c) plane.
    # Input: N x C x H x W. max_pool2d(k=2,s=2) -> N x C x (H/2) x (W/2)
    # then avg_pool2d(k=2,s=2) -> N x C x (H/4) x (W/4)
    # Combined: for each output pixel (oh, ow) in (H/4 x W/4),
    #   we need a 4x4 block of input starting at (oh*4, ow*4).
    #   Step 1: max_pool over 2x2 -> 2x2 intermediate
    #   Step 2: avg_pool over 2x2 of that intermediate -> 1x1 output
    n = tl.program_id(0)
    c = tl.program_id(1)

    base = x_ptr + (n * C + c) * H * W

    for oh in range(0, out_h, BLOCK_H):
        for ow in range(0, out_w, BLOCK_W):
            # 4x4 input block for each output pixel
            # oh*4 .. oh*4+3, ow*4 .. ow*4+3
            rows = oh * 4 + tl.arange(0, 4)
            cols = ow * 4 + tl.arange(0, 4)
            # Load 4x4 block
            block = tl.load(base + rows[:, None] * W + cols[None, :])
            # Reshape to 2x2x2x2: [oh_block, ow_block, intra_h, intra_w]
            # block[i*2+j, k*2+l] where i,j in {0,1} for the 2x2 grid, k,l in {0,1} for intra
            # Step 1: max over 2x2 sub-blocks
            # block shape: [4, 4] = [2*2, 2*2]
            # reshape to [2, 2, 2, 2]
            b = tl.reshape(block, (2, 2, 2, 2))
            # max over last two dims (the 2x2 kernel)
            max_pooled = tl.max(b, axis=(2, 3))  # shape [2, 2]
            # Step 2: avg over the 2x2 result
            result = tl.mean(max_pooled, axis=(0, 1))
            # Store
            out_base = out_ptr + (n * C + c) * out_h * out_w
            tl.store(out_base + oh * out_w + ow, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out_h = H // 4
        out_w = W // 4
        out = torch.empty((N, C, out_h, out_w), device=x.device, dtype=x.dtype)
        _maxavg_pool_kernel[(N, C)](
            x, out, N, C, H, W, out_h, out_w,
            BLOCK_H=1, BLOCK_W=1,
        )
        return out
