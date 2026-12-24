import torch
import triton
import triton.language as tl


@triton.jit
def _abs_digamma_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    stride = num_progs * BLOCK
    for base in range(0, n_elements, stride):
        offs = base + pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        x = tl.abs(x)
        # digamma via recurrence: reduce to [1,2) then use series around 1
        # psi(x) = psi(x+m) - sum_{k=0}^{m-1} 1/(x+k), choose m so x+m in [1,2)
        # then psi(y) for y in [1,2): psi(y) = -gamma + sum_{k=1}^{K} (-1)^{k+1} zeta(k+1)*(y-1)^k
        # Simpler robust approach: use the identity psi(x) = -gamma - 1/x + sum_{k=1}^{N} 1/(x+k) - tail
        # Use series: psi(x) = log(x) - 1/(2x) - sum_{n=1}^{M} B_{2n}/(2n x^{2n})  (large x)
        # For general x, first shift up to a large value then apply asymptotic.
        # Shift x up so it is large (>= 32), accumulate the recurrence correction.
        m = 32
        # psi(x) = psi(x+m) - sum_{k=0}^{m-1} 1/(x+k)
        k = tl.arange(0, 32)
        shift_sum = tl.sum(1.0 / (x + k), axis=0)
        y = x + m  # now y >= 32 for x>=0; but x can be 0 -> y=32
        # asymptotic: psi(y) = log(y) - 1/(2y) - 1/(12 y^2) + 1/(120 y^4) - 1/(252 y^6) + 1/(240 y^8)
        inv = 1.0 / y
        inv2 = inv * inv
        psi_y = (tl.log(y) - 0.5 * inv - inv2 / 12.0
                 + (inv2 * inv2) / 120.0
                 - (inv2 * inv2 * inv2) / 252.0
                 + (inv2 * inv2 * inv2 * inv2) / 240.0)
        result = psi_y - shift_sum
        result = tl.where(mask, result, 0.0)
        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 200
        grid = (256,)
        _abs_digamma_kernel[grid](x, out, n_elements, BLOCK=BLOCK,
                                  num_warps=4)
        return out
