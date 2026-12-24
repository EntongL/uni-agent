import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_sigmoid_kernel(x_ptr, out_ptr, B, H: tl.constexpr, W: tl.constexpr):
    b = tl.program_id(0)
    base = b * H * W
    rows = tl.arange(0, H)
    cols = tl.arange(0, W)
    x = tl.load(x_ptr + base + rows[:, None] * W + cols[None, :])
    x_max = tl.max(x, 0)
    x_shift = x - x_max
    exp_x = tl.exp(x_shift)
    denom = tl.sum(exp_x, 0)
    softmax = exp_x / denom
    result = tl.sigmoid(softmax)
    tl.store(out_ptr + base + rows[:, None] * W + cols[None, :], result)


class ModelNew(torch.nn.Module):
    def forward(self, x):
        out = torch.empty_like(x)
        B, H, W = x.shape
        grid = (B,)
        _softmax_sigmoid_kernel[grid](x, out, B, H=H, W=W)
        return out
