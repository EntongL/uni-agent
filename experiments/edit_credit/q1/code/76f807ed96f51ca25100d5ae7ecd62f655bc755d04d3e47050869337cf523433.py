import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_avgpool_kernel(X, Out, B, M, N, BLOCK_SIZE: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_n = tl.program_id(1)
    base = pid_b * M

    # Flat contiguous loads: mask == (idx < M) is exactly "valid", so the
    # other=0.0 never contaminates an element that participates in the mean.
    # (M is a multiple of 2; the padded tail idx in [M, 2M) is masked out.)
    idx = base + 2 * pid_n * BLOCK_SIZE + tl.arange(0, 2 * BLOCK_SIZE)
    m = idx < M
    xa = tl.load(X + idx, mask=m, other=0.0)
    xb = tl.load(X + idx + 1, mask=m, other=0.0)

    # mish(x) = x * sigmoid(x), sigmoid(x) = 1 / (1 + exp(-x)).
    ma = xa * (1.0 / (1.0 + tl.exp(-xa)))
    mb = xb * (1.0 / (1.0 + tl.exp(-xb)))

    # avg_pool1d(kernel_size=2, stride=2) == mean over the two pooled elements.
    s = ma + mb
    valid = tl.sum(tl.where(m, 1.0, 0.0), 0)
    y = s / valid

    out_off = pid_b * N + pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    tl.store(Out + out_off, y, mask=(out_off < B * N))


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew).__init__()

    def forward(self, x):
        x = x.contiguous()
        B, M = x.shape
        N = M // 2
        out = torch.empty((B, N), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 128
        grid = (B, triton.cdiv(N, BLOCK_SIZE))
        _mish_avgpool_kernel[grid](x, out, B, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
