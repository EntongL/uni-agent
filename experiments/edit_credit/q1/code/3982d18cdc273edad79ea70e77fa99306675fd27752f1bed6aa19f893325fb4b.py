import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_adaptive_avg_pool_kernel(
    x_ptr, out_ptr,
    N, C, H, W, OH, OW,
    TOTAL,
):
    pid = tl.program_id(0)
    stride = tl.num_programs(0)
    for idx in range(pid, TOTAL, stride):
        # idx over N*C*OH*OW
        o = idx % (OH * OW)
        nc = idx // (OH * OW)
        c = nc % C
        n = nc // C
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
        tl.store(out_ptr + idx, result)


class ModelNew(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        self.output_size = output_size

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        OH, OW = self.output_size
        out = torch.empty((N, C, OH, OW), dtype=x.dtype, device=x.device)
        total = N * C * OH * OW
        grid = (256,)
        _sqrt_adaptive_avg_pool_kernel[grid](
            x, out, N, C, H, W, OH, OW, total,
        )
        return out
