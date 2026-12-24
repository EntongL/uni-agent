import torch
import triton
import triton.language as tl


@triton.jit
def _argmax_sinc_kernel(x_ptr, out_ptr, B, C, HW, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    # x: (B, C, HW) row-major contiguous; out: (B, HW)
    # argmax over dim=1 (c in 0..C-1) with torch's first-occurrence tie rule,
    # then sinc(v) = sin(pi*v)/(pi*v) with sinc(0)=1, computed in fp64 then cast.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    x_ptr = x_ptr + pid_b * C * HW
    row0 = pid_m * BLOCK_H
    col0 = pid_n * BLOCK_W

    r = row0 + tl.arange(0, BLOCK_H)
    c = col0 + tl.arange(0, BLOCK_W)
    mrow = r < HW
    mcol = c < HW
    mask = mrow[:, None] & mcol[None, :]

    base = r[:, None] * C + c[None, :]
    v0 = tl.load(x_ptr + (0 * HW) + base, mask=mask, other=float('-inf'))
    v1 = tl.load(x_ptr + (1 * HW) + base, mask=mask, other=float('-inf'))
    v2 = tl.load(x_ptr + (2 * HW) + base, mask=mask, other=float('-inf'))

    # first-occurrence argmax over dim 1 (c), matching torch.argmax
    idx = tl.where(v1 > v0, 1, 0)
    best = tl.maximum(v0, v1)
    idx = tl.where(v2 > best, 2, idx)
    best = tl.maximum(best, v2)

    idxf = idx.to(tl.float64)
    t = 3.14159265358979323846264338327950288 * idxf
    st = tl.sin(t)
    nz = (idxf != 0)
    val = tl.where(nz, st / t, 1.0)
    val = tl.where(mask, val, 0.0)

    optr = out_ptr + pid_b * HW + r[:, None] * HW + c[None, :]
    tl.store(optr, val.to(optr.dtype.element_ty), mask=mask)


def _block_pow2(n):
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

        if C == 3:
            BLOCK_H = _block_pow2(H)
            BLOCK_W = _block_pow2(W)
            grid = (triton.cdiv(HW, BLOCK_H), triton.cdiv(HW, BLOCK_W), B)
            _argmax_sinc_kernel[grid](x, out, B, C, HW, BLOCK_H, BLOCK_W)
        else:
            # generic fallback: argmax over dim=1 via loop, then sinc elementwise
            _generic_argmax_sinc(x, out, B, C, H, W, HW)

        return out.reshape(B, H, W)


def _generic_argmax_sinc(x, out, B, C, H, W, HW):
    BLOCK_H = _block_pow2(H)
    BLOCK_W = _block_pow2(W)
    grid = (triton.cdiv(HW, BLOCK_H), triton.cdiv(HW, BLOCK_W), B)
    _argmax_sinc_loop_kernel[grid](x, out, B, C, HW, BLOCK_H, BLOCK_W, C_MAX=triton.next_power_of_2(C))


@triton.jit
def _argmax_sinc_loop_kernel(x_ptr, out_ptr, B, C, HW, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr, C_MAX: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)
    x_ptr = x_ptr + pid_b * C * HW

    r = pid_m * BLOCK_H + tl.arange(0, BLOCK_H)
    c = pid_n * BLOCK_W + tl.arange(0, BLOCK_W)
    mask = (r < HW)[:, None] & (c < HW)[None, :]
    base = r[:, None] * C + c[None, :]

    best = tl.full([BLOCK_H, BLOCK_W], float('-inf'), tl.float32)
    bestidx = tl.zeros([BLOCK_H, BLOCK_W], tl.int32)
    for k in range(0, C):
        vk = tl.load(x_ptr + (k * HW) + base, mask=mask, other=float('-inf'))
        better = (vk > best)
        best = tl.where(better, vk, best)
        bestidx = tl.where(better, k, bestidx)

    idxf = bestidx.to(tl.float64)
    t = 3.14159265358979323846264338327950288 * idxf
    st = tl.sin(t)
    nz = (idxf != 0)
    val = tl.where(nz, st / t, 1.0)
    val = tl.where(mask, val, 0.0)

    optr = out_ptr + pid_b * HW + r[:, None] * HW + c[None, :]
    tl.store(optr, val.to(optr.dtype.element_ty), mask=mask)
