import torch
import triton
import triton.language as tl


@triton.jit
def _std_addcmul_kernel(X, Out,
                        C, HW,
                        R,
                        BLOCK: tl.constexpr):
    # One program per batch row.
    # x[b] is a contiguous C*HW slice (dim=1 is contiguous and innermost).
    row = tl.program_id(0)
    base = X + row * C * HW
    out_base = Out + row * C * HW

    n = tl.full((), C * HW, dtype=tl.float32)

    # Pass 1: sum of x -> mean.
    s1 = tl.zeros((), dtype=tl.float32)
    for r in range(R):
        off = r * BLOCK
        mask = off + tl.arange(0, BLOCK) < C * HW
        x = tl.load(base + off + tl.arange(0, BLOCK), mask=mask, other=0.0)
        s1 += tl.sum(x)
    mean = s1 / n

    # Pass 2: sum of (x - mean)^2 -> unbiased variance -> std.
    s2 = tl.zeros((), dtype=tl.float32)
    for r in range(R):
        off = r * BLOCK
        mask = off + tl.arange(0, BLOCK) < C * HW
        x = tl.load(base + off + tl.arange(0, BLOCK), mask=mask, other=0.0)
        dx = x - mean
        s2 += tl.sum(dx * dx)
    var = s2 / (n - 1.0)
    std = tl.sqrt(var)

    # Pass 3: out = std + std * x = std * (x + 1).
    for r in range(R):
        off = r * BLOCK
        mask = off + tl.arange(0, BLOCK) < C * HW
        x = tl.load(base + off + tl.arange(0, BLOCK), mask=mask, other=0.0)
        y = std * (x + 1.0)
        tl.store(out_base + off + tl.arange(0, BLOCK), y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_size):
        super().__init__()
        self.input_size = input_size
        self.reduction_size = reduction_size

    def forward(self, x):
        batch, C, H, W = x.shape
        total = C * H * W
        out = torch.empty_like(x)
        BLOCK = 1024
        R = triton.cdiv(total, BLOCK)
        _std_addcmul_kernel[(batch,)](
            x, out, C, H * W, R, BLOCK=BLOCK,
        )
        return out
