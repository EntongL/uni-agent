import torch
import triton
import triton.language as tl


@triton.jit
def _argmax_sinc_kernel(X, OUT, B, M, CHUNK, BC: tl.constexpr):
    # X : 2d (B*K, M), row b*K+k contiguous over m in [0,M)
    # OUT : 2d (B, M)
    c = tl.program_id(1)
    cc = c * BC + tl.arange(0, BC)
    in_c = cc < CHUNK
    NEG = float("-inf")

    for b in range(B):
        mrow = tl.program_id(0) * BC + tl.arange(0, BC)
        base = b * M + mrow
        a0 = base + cc
        # out-of-bounds lanes must NOT poison the argmax comparison,
        # so clamp every lane's loaded value to -inf outside in_c.
        v0 = tl.load(X + a0, mask=in_c, other=0.0)
        v1 = tl.load(X + a0 + M, mask=in_c, other=0.0)
        v2 = tl.load(X + a0 + 2 * M, mask=in_c, other=0.0)
        v0 = tl.where(in_c, v0, NEG)
        v1 = tl.where(in_c, v1, NEG)
        v2 = tl.where(in_c, v2, NEG)

        # argmax over channels, tie -> lowest k
        bsel = tl.where(v1 > v0, 1, 0)
        vb = tl.where(bsel == 1, v1, v0)
        bsel = tl.where(v2 > vb, 2, bsel)
        vb = tl.where(bsel == 2, v2, vb)

        idx = bsel.to(tl.float32)
        pidx = 3.141592653589793 * idx
        s = tl.sin(pidx) / pidx
        s = tl.where(idx == 0.0, 1.0, s)
        tl.store(OUT + base + cc, s, mask=in_c)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, K, H, W = x.shape
        M = H * W
        x2d = x.reshape(B * K, M).contiguous()
        out = torch.empty((B, M), dtype=torch.float32, device=x.device)

        BC = 64
        NB = 1024
        CHUNK = BC * NB
        grid = (B, (M + CHUNK - 1) // CHUNK)
        _argmax_sinc_kernel[grid](x2d, out, B, M, CHUNK, BC=BC)
        return out.view(B, H, W)
