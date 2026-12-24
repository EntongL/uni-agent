import torch
import triton
import triton.language as tl


@triton.jit
def _flip_clip_kernel(x_ptr, out_ptr,
                      S0, S1, S2, S3,
                      BLK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLK + tl.arange(0, BLK)
    n = S0 * S1 * S2 * S3
    mask = offs < n

    i = offs // (S1 * S2 * S3)
    rem = offs % (S1 * S2 * S3)
    j = rem // (S2 * S3)
    rem2 = rem % (S2 * S3)
    k = rem2 // S3
    l = rem2 % S3

    src_i = S0 - 1 - i
    src_j = S1 - 1 - j

    src_flat = ((src_i * S1 + src_j) * S2 + k) * S3 + l

    x = tl.load(x_ptr + src_flat, mask=mask)
    x = tl.clamp(x, -1.0, 1.0)
    tl.store(out_ptr + offs, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        s0, s1, s2, s3 = x.shape
        out = torch.empty_like(x)
        n = s0 * s1 * s2 * s3
        BLK = 128
        grid = (triton.cdiv(n, BLK),)
        _flip_clip_kernel[grid](x, out, s0, s1, s2, s3, BLK=BLK)
        return out
