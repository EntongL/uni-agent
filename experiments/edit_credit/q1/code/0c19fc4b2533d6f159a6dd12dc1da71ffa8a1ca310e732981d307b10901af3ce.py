import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_mish_kernel(X, Out, NUM, D1, S0, S1, S2, S3, BLOCK: tl.constexpr):
    # x shape: (S0, D1, S2, S3); cumsum along dim 1 (length D1), then mish.
    # Each program handles one (s0, s2, s3) column along dim 1 (BLOCK >= D1).
    for col in range(tl.program_id(0), NUM, tl.num_programs(0)):
        s3 = col % S3
        t = col // S3
        s2 = t % S2
        s0 = t // S2
        base = s0 * S0 + s2 * S2 + s3 * S3
        offs = tl.arange(0, BLOCK)
        mask = offs < D1
        x = tl.load(X + base + offs * S1, mask=mask, other=0.0).to(tl.float32)
        acc = tl.cumsum(x, axis=0)
        out = acc * tl.sigmoid(acc)
        tl.store(Out + base + offs * S1, out.to(Out.dtype.element_ty), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        s0, d1, s2, s3 = x.shape
        num = s0 * s2 * s3
        grid = (256,)
        _cumsum_mish_kernel[grid](
            x, out, num, d1,
            x.stride(0), x.stride(1), x.stride(2), x.stride(3),
            BLOCK=32,
        )
        return out
