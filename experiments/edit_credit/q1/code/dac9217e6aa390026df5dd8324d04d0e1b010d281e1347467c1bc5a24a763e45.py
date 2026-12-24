import torch
import triton
import triton.language as tl


@triton.jit
def _argmax_sinc_kernel(X, Out,
                        HW,
                        N,
                        NTILE,
                        BLOCK_SIZE: tl.constexpr,
                        NUM_C: tl.constexpr):
    # sinc(argmax(x, dim=1)) for a [B, C, H, W] input, output [B, H, W].
    # X is contiguous NCHW: element (b, c, hw) is at flat index b*C*HW + c*HW + hw.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for t in tl.range(pid, NTILE, nprog):
        f0 = t * BLOCK_SIZE
        offs = tl.arange(0, BLOCK_SIZE)
        f = f0 + offs
        mask = f < N

        # Use int64 for all address arithmetic to avoid any 32-bit overflow.
        b = (f // HW).to(tl.int64)
        hw = (f - (f // HW) * HW).to(tl.int64)

        # Base offset of channel c=0 for this spatial element (b, hw).
        base = b * (HW * NUM_C) + hw

        max_v = tl.full((BLOCK_SIZE,), float('-inf'), tl.float32)
        max_i = tl.zeros((BLOCK_SIZE,), tl.int32)
        for c in tl.static_range(NUM_C):
            # X[(b, c, hw)] -> flat b*C*HW + c*HW + hw = base + c*HW + hw? base already
            # includes b*C*HW + hw, so add c*HW.
            x = tl.load(X + (base + c * HW), mask=mask, other=float('-inf'))
            is_new_max = (x > max_v) & mask
            max_v = tl.where(is_new_max, x, max_v)
            max_i = tl.where(is_new_max, c, max_i)

        # sinc(m) = sin(pi*m)/(pi*m), sinc(0) = 1.  m is a non-negative integer so
        # pi*m is an exact integer multiple of pi: fp32 tl.sin(pi*k) yields the ~1e-8
        # residue that torch's sinc reproduces.
        PI = tl.constexpr(3.14159265358979323846264338327950288)
        m = max_i.to(tl.float32)
        denom = PI * m
        val = tl.where(denom == 0.0, 1.0, tl.sin(denom) / denom)
        tl.store(Out + f, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        HW = H * W
        N = B * HW
        out = torch.empty((B, H, W), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 256
        NTILE = triton.cdiv(N, BLOCK_SIZE)
        grid = (256,)
        _argmax_sinc_kernel[grid](x, out, HW, N, NTILE,
                                  BLOCK_SIZE=BLOCK_SIZE, NUM_C=C)
        return out


if __name__ == "__main__":
    m = ModelNew()
    x = torch.randn(16, 3, 256, 256)
    print(m(x).shape)
