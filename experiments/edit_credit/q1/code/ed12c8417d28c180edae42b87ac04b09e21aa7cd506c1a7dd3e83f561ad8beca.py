import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_all_kernel(x_ptr, out_ptr, H, W, total, threshold, N: tl.constexpr, C: tl.constexpr):
    num = tl.num_programs(0)
    n_off = tl.arange(0, N)
    c_off = tl.arange(0, C)
    idx_base = (n_off[:, None] * C + c_off[None, :]) * H * W
    for start in range(tl.program_id(0), total, num):
        h = start // W
        w = start % W
        vals = tl.load(x_ptr + idx_base + h * W + w)
        mask = vals > threshold
        all_true = tl.min(mask.to(tl.float32))
        res = tl.where(all_true == 1.0, 0, -1)
        tl.store(out_ptr + start, res)


class ModelNew(nn.Module):
    def __init__(self, input_dim, threshold_value, argmax_dim):
        super().__init__()
        self.threshold_value = threshold_value
        self.argmax_dim = argmax_dim

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        N = shape[0]
        C = shape[1]
        H = shape[2]
        W = shape[3]
        total = H * W
        out = torch.empty((H, W), device=x.device, dtype=torch.int64)
        grid = (256,)
        _argmax_all_kernel[grid](x, out, H, W, total, self.threshold_value, N=N, C=C)
        return out
