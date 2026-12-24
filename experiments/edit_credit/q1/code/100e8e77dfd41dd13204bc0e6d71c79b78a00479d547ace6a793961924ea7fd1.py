import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_kernel(
    X,
    Out,
    weight,
    B,
    N,
    eps,
    BLOCK_C: tl.constexpr,
):
    # Each program normalizes one batch element over its N = S*F features.
    pid = tl.program_id(0)
    if pid >= B:
        return
    base = pid * N
    # Pass 1: sum of squares over all N features (loop tiles with num_programs).
    ss = 0.0
    for off in tl.range(0, N, BLOCK_C, num_stages=4):
        cols = off + tl.arange(0, BLOCK_C)
        cmask = cols < N
        x = tl.load(X + base + cols, mask=cmask, other=0.0).to(tl.float32)
        ss += tl.sum(x * x)
    rstd = 1.0 / tl.sqrt(ss / N + eps)
    # Pass 2: normalize and apply weight.
    for off in tl.range(0, N, BLOCK_C, num_stages=4):
        cols = off + tl.arange(0, BLOCK_C)
        cmask = cols < N
        x = tl.load(X + base + cols, mask=cmask, other=0.0).to(tl.float32)
        w = tl.load(weight + cols, mask=cmask, other=0.0).to(tl.float32)
        y = x * rstd * w
        tl.store(Out + base + cols, y.to(Out.dtype.element_ty), mask=cmask)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps):
        super().__init__()
        self.eps = eps
        if isinstance(normalized_shape, (tuple, list)):
            self.norm_shape = tuple(int(s) for s in normalized_shape)
            self.cols = int(normalized_shape[-1])
        else:
            self.norm_shape = (int(normalized_shape),)
            self.cols = int(normalized_shape)
        # Learnable per-feature weight, mirroring nn.RMSNorm (default ones).
        self.weight = nn.Parameter(torch.ones(self.cols))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N = 1
        for s in self.norm_shape:
            N *= s
        shape = x.shape
        B = x.numel() // N
        x2 = x.reshape(B, N)
        out = torch.empty_like(x2)
        BLOCK_C = triton.next_power_of_2(N)
        grid = (256,)
        _rmsnorm_kernel[grid](
            x2,
            out,
            self.weight,
            B,
            N,
            self.eps,
            BLOCK_C=BLOCK_C,
            num_warps=4,
        )
        return out.reshape(shape)
