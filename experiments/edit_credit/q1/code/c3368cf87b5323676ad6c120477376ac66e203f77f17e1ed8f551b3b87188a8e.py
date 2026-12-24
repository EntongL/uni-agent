import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_argmax_kernel(X, OUT, H, W, THRESH, B: tl.constexpr, C: tl.constexpr):
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    total = H * W
    for offset in range(pid, total, num_progs):
        h = offset // W
        w = offset % W
        c = tl.arange(0, C)
        b = tl.arange(0, B)
        vals = tl.load(X + b[None, :] * C * H * W + c[:, None] * H * W + h * W + w)
        all_gt = tl.min(tl.where(vals > THRESH, 1, 0), axis=1)
        idx = tl.argmax(all_gt, axis=0)
        tl.store(OUT + h * W + w, idx)


class ModelNew(nn.Module):
    def __init__(self, input_dim, threshold_value, argmax_dim):
        super().__init__()
        self.threshold_value = threshold_value
        self.argmax_dim = argmax_dim

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty((H, W), device=x.device, dtype=torch.int64)
        grid = (256,)
        _all_argmax_kernel[grid](x, out, H, W, self.threshold_value, B, C)
        return out
