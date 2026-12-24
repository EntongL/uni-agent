import torch
import triton
import triton.language as tl


@triton.jit
def _max_avg_pool_kernel(x, out, N, C, H, W):
    pid = tl.program_id(0)
    j = tl.program_id(1)
    i = pid % 8
    c = (pid // 8) % C
    n = pid // (8 * C)

    base = (n * C + c) * H * W

    r0 = 2 * i
    r1 = 2 * i + 1
    r2 = 2 * i + 2
    r3 = 2 * i + 3
    c0 = 2 * j
    c1 = 2 * j + 1
    c2 = 2 * j + 2
    c3 = 2 * j + 3

    m00 = tl.maximum(tl.maximum(tl.load(x + base + r0 * W + c0),
                                tl.load(x + base + r0 * W + c1)),
                     tl.maximum(tl.load(x + base + r1 * W + c0),
                                tl.load(x + base + r1 * W + c1)))
    m01 = tl.maximum(tl.maximum(tl.load(x + base + r0 * W + c2),
                                tl.load(x + base + r0 * W + c3)),
                     tl.maximum(tl.load(x + base + r1 * W + c2),
                                tl.load(x + base + r1 * W + c3)))
    m10 = tl.maximum(tl.maximum(tl.load(x + base + r2 * W + c0),
                                tl.load(x + base + r2 * W + c1)),
                     tl.maximum(tl.load(x + base + r3 * W + c0),
                                tl.load(x + base + r3 * W + c1)))
    m11 = tl.maximum(tl.maximum(tl.load(x + base + r2 * W + c2),
                                tl.load(x + base + r2 * W + c3)),
                     tl.maximum(tl.load(x + base + r3 * W + c2),
                                tl.load(x + base + r3 * W + c3)))

    result = (m00 + m01 + m10 + m11) / 4.0

    out_idx = (n * C + c) * 64 + i * 8 + j
    tl.store(out + out_idx, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty((N, C, 8, 8), device=x.device, dtype=x.dtype)
        grid = (N * C * 8, 8)
        _max_avg_pool_kernel[grid](x, out, N, C, H, W)
        return out
