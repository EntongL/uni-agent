import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    a = tl.abs(x)
    # digamma via reflection / asymptotic expansion
    # digamma(z) for z>0:
    #   digamma(z) = ln(z) - 1/(2z) - sum_{k=1}^{N} B_{2k}/(2k z^{2k})  (asymptotic)
    # Use a stable series: digamma(z) = digamma(z+m) - sum_{k=0}^{m-1} 1/(z+k)
    # Bring z into a region where asymptotic works well (z >= 8).
    result = tl.zeros([BLOCK], dtype=tl.float32)
    # subtract terms to shift up
    m = 8
    z = a
    # sum of 1/(z+k) for k=0..m-1
    k = tl.arange(0, 16)
    kmask = k < m
    shift_sum = tl.where(kmask[None, :], 1.0 / (z[:, None] + k[None, :]), 0.0)
    shift_sum = tl.sum(shift_sum, axis=1)
    z = a + m
    # asymptotic expansion for digamma(z), z large:
    # digamma(z) = ln(z) - 1/(2z) - 1/(12 z^2) + 1/(120 z^4) - 1/(252 z^6) + 1/(240 z^8) - 5/(660 z^10)
    inv_z = 1.0 / z
    inv_z2 = inv_z * inv_z
    result = (tl.log(z)
              - 0.5 * inv_z
              - inv_z2 * (1.0 / 12.0
                          - inv_z2 * (1.0 / 120.0
                                      - inv_z2 * (1.0 / 252.0
                                                  - inv_z2 * (1.0 / 240.0
                                                              - inv_z2 * (5.0 / 660.0)))))
    result = result - shift_sum
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n_elements, BLOCK),)
        _digamma_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
