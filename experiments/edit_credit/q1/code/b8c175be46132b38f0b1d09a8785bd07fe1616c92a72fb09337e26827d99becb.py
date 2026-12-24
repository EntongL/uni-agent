import torch
import triton
import triton.language as tl


@triton.jit
def _argmax_sinc_kernel(x_ptr, out_ptr, HW, W, BLOCK_N: tl.constexpr):
    # x: (B, 3, HW) row-major contiguous, HW = H*W, W = width of one output row.
    # out: (B, HW)
    # argmax over dim=1 (c in 0..2) with torch's first-occurrence tie rule,
    # then sinc(v) = sin(pi*v)/(pi*v) with sinc(0)=1, computed in fp32.
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_b = tl.program_id(2)

    x_base = x_ptr + pid_b * 3 * HW + pid_h * W
    out_base = out_ptr + pid_b * HW + pid_h * W

    cols = pid_w * BLOCK_N + tl.arange(0, BLOCK_N)
    c_mask = cols < W                       # 1-D rank mask -> real loads/stores
    base = x_base + cols                    # [BLOCK_N]

    v0 = tl.load(base, mask=c_mask, other=float("-inf"))
    v1 = tl.load(base + HW, mask=c_mask, other=float("-inf"))
    v2 = tl.load(base + 2 * HW, mask=c_mask, other=float("-inf"))

    # first-occurrence argmax over dim=1 (c), matching torch.argmax
    idx = tl.where(v1 > v0, 1, 0)
    best = tl.maximum(v0, v1)
    idx = tl.where(v2 > best, 2, idx)

    idxf = idx.to(tl.float32)
    t = 3.14159265358979323846264338327950288 * idxf
    st = tl.sin(t)
    nz = (idxf != 0)
    val = tl.where(nz, st / t, 1.0)

    tl.store(out_base + cols, val.to(out_ptr.dtype.element_ty), mask=c_mask)


def _pow2ceil(n):
    b = 1
    while b < n:
        b *= 2
    return b


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        HW = H * W
        x = x.contiguous()
        out = torch.empty((B, HW), dtype=x.dtype, device=x.device)

        # Per-row 1-D tiling over the W output columns.  BLOCK_N is a power of
        # two chosen so the on-chip working set stays inside the accelerator
        # budget while the rank-1 mask keeps every tensor broadcast-consistent.
        BLOCK_N = _pow2ceil(W)
        if BLOCK_N > 256:
            BLOCK_N = 256
        grid = (H, triton.cdiv(W, BLOCK_N), B)
        _argmax_sinc_kernel[grid](x, out, HW, W, BLOCK_N=BLOCK_N)
        return out.reshape(B, H, W)
