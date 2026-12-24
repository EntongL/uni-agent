import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_sigmoid_kernel(x_ptr, out_ptr, H, W, BM: tl.constexpr):
    # grid: (B, W // BM)
    b = tl.program_id(0)
    wt = tl.program_id(1)
    base = b * H * W
    cols = wt * BM + tl.arange(0, BM)
    rows = tl.arange(0, H)
    x = tl.load(x_ptr + base + rows * W + cols)
    x_max = tl.max(x, 0)
    x_shift = x - x_max
    exp_x = tl.exp(x_shift)
    denom = tl.sum(exp_x, 0)
    softmax = exp_x / denom
    result = tl.sigmoid(softmax)
    tl.store(out_ptr + base + rows * W + cols, result)


class ModelNew(torch.nn.Module):
    def forward(self, x):
        out = torch.empty_like(x)
        B, H, W = x.shape
        BM = 32
        grid = (B, triton.cdiv(W, BM))
        _softmax_sigmoid_kernel[grid](x, out, H, W, BM=BM)
        return out
