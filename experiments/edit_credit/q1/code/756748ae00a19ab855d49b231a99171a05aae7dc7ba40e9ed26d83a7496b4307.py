import torch
import triton
import triton.language as tl


@triton.jit
def _argmax_sinc_c3_kernel(x_ptr, out_ptr, HW, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    # x: (B, 3, HW) row-major contiguous; out: (B, HW)
    # argmax over dim=1 (c in 0..2) with torch's first-occurrence tie rule,
    # then sinc(v) = sin(pi*v)/(pi*v) with sinc(0)=1, computed in fp32.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    x_ptr = x_ptr + pid_b * 3 * HW
    r = pid_m * BLOCK_H + tl.arange(0, BLOCK_H)
    c = pid_n * BLOCK_W + tl.arange(0, BLOCK_W)
    mask = (r < HW)[:, None] & (c < HW)[None, :]
    base = r[:, None] * 3 + c[None, :]

    v0 = tl.load(x_ptr + base, mask=mask, other=float('-inf'))
    v1 = tl.load(x_ptr + (HW) + base, mask=mask, other=float('-inf'))
    v2 = tl.load(x_ptr + (2 * HW) + base, mask=mask, other=float('-inf'))

    # first-occurrence argmax over dim 1 (c), matching torch.argmax
    idx = tl.where(v1 > v0, 1, 0)
    best = tl.maximum(v0, v1)
    idx = tl.where(v2 > best, 2, idx)
    best = tl.maximum(best, v2)

    idxf = idx.to(tl.float32)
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
            _argmax_sinc_c3_kernel[grid](x, out, HW, BLOCK_H, BLOCK_W)
        else:
            # generic fallback: argmax over dim=1 via loop, then sinc elementwise
            BLOCK_H = _block_pow2(H)
            BLOCK_W = _block_pow2(W)
            grid = (triton.cdiv(HW, BLOCK_H), triton.cdiv(HW, BLOCK_W), B)
            _argmax_sinc_loop_kernel[grid](x, out, HW, C, BLOCK_H, BLOCK_W)

        return out.reshape(B, H, W)


@triton.jit
def _argmax_sinc_loop_kernel(x_ptr, out_ptr, HW, C, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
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
    for k in tl.range(0, C):
        vk = tl.load(x_ptr + (k * HW) + base, mask=mask, other=float('-inf'))
        better = (vk > best)
        best = tl.where(better, vk, best)
        bestidx = tl.where(better, k, bestidx)

    idxf = bestidx.to(tl.float32)
    t = 3.14159265358979323846264338327950288 * idxf
    st = tl.sin(t)
    nz = (idxf != 0)
    val = tl.where(nz, st / t, 1.0)
    val = tl.where(mask, val, 0.0)

    optr = out_ptr + pid_b * HW + r[:, None] * HW + c[None, :]
    tl.store(optr, val.to(optr.dtype.element_ty), mask=mask)
