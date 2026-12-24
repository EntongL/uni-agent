import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(
    x_ptr,
    t1_ptr,
    t2_ptr,
    out_ptr,
    n1,
    n2,
    B,
    C0,
    C1,
    C2,
    H,
    W,
    divisor,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)

    c2 = C0 * C1 * H * W
    c1 = C1 * H * W
    c0 = H * W

    for base in tl.range(pid * BLOCK, B * C2, BLOCK * tl.num_programs(0)):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < B * C2

        b = offs // c2
        r = offs % c2
        c = r // c1
        rw = r % c0

        val = tl.load(x_ptr + b * c2 + c * c0 + rw, mask=mask) / divisor
        val = tl.where(c < C0, val, tl.load(t1_ptr + (c - C0), mask=mask & (c < C1)))
        val = tl.where(c < C1, val, tl.load(t2_ptr + (c - C1), mask=mask))

        tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor

    def forward(self, x):
        B, C0, H, W = x.shape
        n1 = self.tensor1.shape[0]
        n2 = self.tensor2.shape[0]
        C1 = C0 + n1
        C2 = C1 + n2

        out = torch.empty((B, C2, H, W), device=x.device, dtype=x.dtype)

        if C2 == C0 and n1 == 0 and n2 == 0:
            out.copy_(x)
            return out

        total = B * C2 * H * W
        BLOCK = 1024
        nprog = max(1, min(256, triton.cdiv(total, BLOCK)))

        _div_cat_kernel[(nprog,)](
            x, self.tensor1, self.tensor2, out,
            n1, n2, B, C0, C1, C2, H, W, self.divisor,
            BLOCK=BLOCK,
        )
        return out
