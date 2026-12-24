import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(X, Out, K, R, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    m = pid // R
    r = pid % R
    col = tl.arange(0, BLOCK_K)
    mask = col < K
    vals = tl.load(X + (m * K + col) * R + r, mask=mask, other=3.4028234663852886e38)
    result = tl.min(vals)
    out_val = result * result
    tl.store(Out + pid, out_val)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        M = shape[0]
        K = shape[1]
        R = 1
        for s in shape[2:]:
            R *= s
        out = torch.empty((M * R,), dtype=x.dtype, device=x.device)
        grid = (M * R,)
        _min_mul_kernel[grid](x, out, K, R, BLOCK_K=32)
        return out
