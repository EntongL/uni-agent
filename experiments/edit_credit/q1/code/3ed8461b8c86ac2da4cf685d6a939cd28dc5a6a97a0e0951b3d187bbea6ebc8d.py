import torch
import triton
import triton.language as tl


@triton.jit
def _digamma(x):
    # Asymptotic expansion of the digamma function psi(x) for x > 0.
    # psi(x) ~ ln(x) - 1/(2x) - sum_{k>=1} B_{2k}/(2k x^{2k})
    log_x = tl.log(x)
    inv_x = 1.0 / x
    inv_x2 = inv_x * inv_x
    result = log_x - 0.5 * inv_x
    result = result - (1.0 / 12.0) * inv_x2
    inv_x2 = inv_x2 * inv_x2
    result = result + (1.0 / 120.0) * inv_x2
    inv_x2 = inv_x2 * inv_x2
    result = result - (1.0 / 252.0) * inv_x2
    inv_x2 = inv_x2 * inv_x2
    result = result + (1.0 / 240.0) * inv_x2
    inv_x2 = inv_x2 * inv_x2
    result = result - (5.0 / 660.0) * inv_x2
    return result


@triton.jit
def digamma_cumsum_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # Fully vectorized, single program, no scalar control flow, no f64.
    # The backend lowers f32 load/cumsum/store cleanly but has no f64 cumsum
    # lowering and rejects f64 predicate tensors, so the whole computation is
    # done in f32. The result is returned as an f64 tensor on the host side
    # (see ModelNew.forward), so this kernel only needs to expose the values.
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=1.0).to(tl.float32)
    d = _digamma(x)
    d = tl.where(mask, d, 0.0)
    c = tl.cumsum(d, axis=0)
    tl.store(out_ptr + offs, c)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        BLOCK = triton.next_power_of_2(N)
        buf = torch.empty(BLOCK, dtype=torch.float32, device=x.device)
        digamma_cumsum_kernel[(1,)](x, buf, N, BLOCK=BLOCK)
        return buf[:N].to(x.dtype)
