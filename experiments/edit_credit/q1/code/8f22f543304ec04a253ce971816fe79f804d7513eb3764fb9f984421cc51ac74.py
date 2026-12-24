import torch
import triton
import triton.language as tl


@triton.jit
def _maxavg_pool_kernel(x_ptr, out_ptr, N, C, H, W,
                        out_h, out_w):
    # Each program handles one output pixel (n, c, oh, ow).
    # Input: N x C x H x W.
    # max_pool2d(k=2,s=2) -> N x C x (H/2) x (W/2)
    # avg_pool2d(k=2,s=2) -> N x C x (H/4) x (W/4)
    # For output pixel (oh, ow), the 4x4 input block starts at (oh*4, ow*4).
    # Step 1: max_pool 2x2 on the 4x4 block gives 2x2 intermediate:
    #   interp[0,0] = max(block[0:2, 0:2])
    #   interp[0,1] = max(block[0:2, 2:4])
    #   interp[1,0] = max(block[2:4, 0:2])
    #   interp[1,1] = max(block[2:4, 2:4])
    # Step 2: avg_pool 2x2 on the 2x2 intermediate gives 1x1 output:
    #   result = (interp[0,0] + interp[0,1] + interp[1,0] + interp[1,1]) / 4

    pid = tl.program_id(0)
    # Total output pixels: N * C * out_h * out_w
    # Linearize: pid -> (n, c, oh, ow)
    ow = pid % out_w
    tmp = pid // out_w
    oh = tmp % out_h
    tmp = tmp // out_h
    c = tmp % C
    n = tmp // C

    base = x_ptr + (n * C + c) * H * W
    r0 = oh * 4
    c0 = ow * 4

    # Load the 4x4 block elements individually
    # Row 0
    v00 = tl.load(base + (r0 + 0) * W + (c0 + 0))
    v01 = tl.load(base + (r0 + 0) * W + (c0 + 1))
    v02 = tl.load(base + (r0 + 0) * W + (c0 + 2))
    v03 = tl.load(base + (r0 + 0) * W + (c0 + 3))
    # Row 1
    v10 = tl.load(base + (r0 + 1) * W + (c0 + 0))
    v11 = tl.load(base + (r0 + 1) * W + (c0 + 1))
    v12 = tl.load(base + (r0 + 1) * W + (c0 + 2))
    v13 = tl.load(base + (r0 + 1) * W + (c0 + 3))
    # Row 2
    v20 = tl.load(base + (r0 + 2) * W + (c0 + 0))
    v21 = tl.load(base + (r0 + 2) * W + (c0 + 1))
    v22 = tl.load(base + (r0 + 2) * W + (c0 + 2))
    v23 = tl.load(base + (r0 + 2) * W + (c0 + 3))
    # Row 3
    v30 = tl.load(base + (r0 + 3) * W + (c0 + 0))
    v31 = tl.load(base + (r0 + 3) * W + (c0 + 1))
    v32 = tl.load(base + (r0 + 3) * W + (c0 + 2))
    v33 = tl.load(base + (r0 + 3) * W + (c0 + 3))

    # Step 1: max_pool 2x2
    m00 = tl.maximum(tl.maximum(v00, v01), tl.maximum(v10, v11))
    m01 = tl.maximum(tl.maximum(v02, v03), tl.maximum(v12, v13))
    m10 = tl.maximum(tl.maximum(v20, v21), tl.maximum(v30, v31))
    m11 = tl.maximum(tl.maximum(v22, v23), tl.maximum(v32, v33))

    # Step 2: avg_pool 2x2
    result = (m00 + m01 + m10 + m11) / 4.0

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
        total = N * C * out_h * out_w
        _maxavg_pool_kernel[(total,)](
            x, out, N, C, H, W, out_h, out_w,
        )
        return out
