import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardsigmoid_mean_kernel(X, OUT, C, H, W, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    n = pid // C
    c = pid % C

    base = X + (n * C + c) * (H * W)

    # fp32 accumulate of the per-row hardsigmoid sum.
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for start in range(0, H * W, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        x = tl.load(base + offs, mask=offs < (H * W), other=0.0).to(tl.float32)
        # hardsigmoid: clamp(0.2 * x + 0.5, 0, 1)
        h = 0.2 * x + 0.5
        h = tl.minimum(tl.maximum(h, 0.0), 1.0)
        acc += h

    out = tl.sum(acc) / (H * W)
    tl.store(OUT + pid, out.to(OUT.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        N, C, H, W = x.shape
        # Match the reference operator's dtype semantics: hardsigmoid and mean
        # preserve the input dtype (dtype-preserving on CPU), so the output dtype
        # equals x.dtype. Compute the reduction in fp32, then cast back to x.dtype.
        out = torch.empty((N, C), dtype=x.dtype, device=x.device)
        _hardsigmoid_mean_kernel[(N * C,)](x, out, C, H, W, BLOCK_SIZE=1024)
        return out
