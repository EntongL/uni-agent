import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_mish_kernel(X, Out, NUM, S0, S1, S2, S3, BLOCK: tl.constexpr):
    # x shape: (S0, 3, S2, S3); cumsum along dim 1 (length 3), then mish.
    # Each program handles one (s0, s2, s3) column along dim 1.
    for col in range(tl.program_id(0), NUM, tl.num_programs(0)):
        s3 = col % S3
        t = col // S3
        s2 = t % S2
        s0 = t // S2
        base = s0 * S0 + s2 * S2 + s3 * S3
        x0 = tl.load(X + base).to(tl.float32)
        a0 = x0
        o0 = a0 * tl.sigmoid(a0)
        tl.store(Out + base, o0.to(Out.dtype.element_ty))
        x1 = tl.load(X + base + S1).to(tl.float32)
        a1 = a0 + x1
        o1 = a1 * tl.sigmoid(a1)
        tl.store(Out + base + S1, o1.to(Out.dtype.element_ty))
        x2 = tl.load(X + base + 2 * S1).to(tl.float32)
        a2 = a1 + x2
        o2 = a2 * tl.sigmoid(a2)
        tl.store(Out + base + 2 * S1, o2.to(Out.dtype.element_ty))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        s0, d1, s2, s3 = x.shape
        num = s0 * s2 * s3
        grid = (256,)
        _cumsum_mish_kernel[grid](
            x, out, num,
            x.stride(0), x.stride(1), x.stride(2), x.stride(3),
            BLOCK=1024,
        )
        return out
