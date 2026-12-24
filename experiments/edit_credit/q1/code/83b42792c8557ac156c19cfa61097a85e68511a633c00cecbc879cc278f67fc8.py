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

    # fp32 accumulation of the per-row hardsigmoid sum.
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for start in range(0, H * W, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        x = tl.load(base + offs, mask=offs < (H * W), other=0.0)
        xf = x.to(tl.float32)
        # torch F.hardsigmoid in fp16: clamp(0.2*x + 0.5, 0, 1) rounded to fp16,
        # with the -3/+3 branches producing exact 0.0 / 1.0 (no fp16 error).
        hs = tl.where(xf <= -3.0, 0.0, tl.where(xf >= 3.0, 1.0, 0.2 * xf + 0.5))
        hs = tl.minimum(tl.maximum(hs, 0.0), 1.0)
        hs = hs.to(X.dtype.element_ty)
        acc += hs.to(tl.float32)

    out = tl.sum(acc) / (H * W)
    tl.store(OUT + pid, out.to(OUT.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        N, C, H, W = x.shape
        # Mean over the last two dims. dtype follows torch.mean: fp16 input -> fp32,
        # fp32 input -> fp32. (Kept as float32 to match the golden output dtype.)
        out = torch.empty((N, C), dtype=torch.float32, device=x.device)
        _hardsigmoid_mean_kernel[(N * C,)](x, out, C, H, W, BLOCK_SIZE=1024)
        return out
