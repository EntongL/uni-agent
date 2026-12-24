import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_adaptive_avg_pool_kernel(
    x_ptr, out_ptr,
    N, C, H, W, OH, OW,
):
    n = tl.program_id(0)
    c = tl.program_id(1)
    o = tl.program_id(2)
    oh = o // OW
    ow = o % OW

    h_start = (oh * H) // OH
    h_end = ((oh + 1) * H) // OH
    w_start = (ow * W) // OW
    w_end = ((ow + 1) * W) // OW

    total = 0.0
    count = 0
    for h in range(h_start, h_end):
        for w in range(w_start, w_end):
            x = tl.load(x_ptr + (n * C + c) * H * W + h * W + w)
            total += tl.sqrt(x)
            count += 1

    result = total / count
    tl.store(out_ptr + (n * C + c) * OH * OW + o, result)


class ModelNew(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        self.output_size = output_size

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        OH, OW = self.output_size
        out = torch.empty((N, C, OH, OW), dtype=x.dtype, device=x.device)
        grid = (N, C, OH * OW)
        _sqrt_adaptive_avg_pool_kernel[grid](
            x, out, N, C, H, W, OH, OW,
        )
        return out
