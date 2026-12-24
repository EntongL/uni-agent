import torch
import triton
import triton.language as tl


@triton.jit
def _abs_digamma_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    ax = tl.abs(x)
    # Recurrence sum in float32: S = sum_{k=0}^{15} 1/(ax+k)
    csum = tl.zeros([BLOCK], dtype=tl.float32)
    xx = ax
    for _ in tl.static_range(16):
        csum += 1.0 / xx
        xx = xx + 1.0
    # Head in float64: H = log(z) - 1/(2z) - sum B_{2k}/(2k z^{2k}), z = ax+16
    zf = (ax + 16.0).to(tl.float64)
    inv_z = tl.exp(-tl.log(zf))
    inv_z2 = inv_z * inv_z
    term = (tl.float64(1.0) / 6.0) - (tl.float64(1.0) / 30.0) * inv_z2 \
        + (tl.float64(1.0) / 42.0) * inv_z2 * inv_z2 \
        - (tl.float64(1.0) / 30.0) * inv_z2 * inv_z2 * inv_z2 \
        + (tl.float64(5.0) / 66.0) * inv_z2 * inv_z2 * inv_z2 * inv_z2
    head = tl.log(zf) - tl.float64(0.5) * inv_z - term * inv_z2
    result = (head - csum.to(tl.float64)).to(tl.float32)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n_elements, BLOCK),)
        _abs_digamma_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
