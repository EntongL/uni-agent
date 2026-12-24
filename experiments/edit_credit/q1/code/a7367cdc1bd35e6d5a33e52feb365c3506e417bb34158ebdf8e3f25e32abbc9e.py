import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)

    s1 = tl.sum(x, axis=0)
    s2 = tl.sum(x * x, axis=0)

    # atomic partial reductions
    tl.atomic_add(OUT + 0, s1)
    tl.atomic_add(OUT + 1, s2)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        out = torch.zeros(2, dtype=torch.float32, device=x.device)

        BLOCK_SIZE = 1024
        nprog = (N + BLOCK_SIZE - 1) // BLOCK_SIZE
        if nprog < 1:
            nprog = 1
        _std_kernel[(nprog,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)

        # host-side fp64 finalization for accuracy
        s1 = float(out[0].item())
        s2 = float(out[1].item())
        n = float(N)
        mean = s1 / n
        # torch.std default: unbiased=True (ddof=1)
        var = (s2 - s1 * s1 / n) / (n - 1) if n > 1 else 0.0
        if var < 0:
            var = 0.0
        std = var ** 0.5
        result = torch.tensor(std > 0.0, dtype=torch.bool, device=x.device)
        return result
