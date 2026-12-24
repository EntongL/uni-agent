import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_dim1_sigmoid_kernel(x_ptr, out_ptr, M, K, N,
                             R: tl.constexpr, CB: tl.constexpr, HB: tl.constexpr):
    # Reduce over dim=1 (size R) of x[M, R, K, N] then sigmoid.
    # Each program handles one (m, n) column over a block of CB values along N.
    # The R reduction is split into chunks of HB (constexpr) to keep arange valid.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    cb = tl.arange(0, CB)
    hb = tl.arange(0, HB)
    base0 = x_ptr + pid_m * (R * K * N) + pid_n + cb[None, :]
    acc = tl.full((CB,), float("-inf"), dtype=x_ptr.dtype.element_ty)
    for r0 in tl.static_range(0, R, HB):
        b = base0 + (r0 + hb[:, None]) * (K * N)
        v = tl.load(b)
        acc = tl.maximum(acc, tl.max(v, 0))
    sig = 1.0 / (1.0 + tl.exp(-acc))
    obase = out_ptr + pid_m * (K * N) + pid_n + cb
    tl.store(obase, sig)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, R, K, N = x.shape
        out = torch.empty((M, 1, K, N), dtype=x.dtype, device=x.device)
        CB = min(1024, triton.next_power_of_2(N))
        HB = 64
        if R % HB != 0:
            HB = 32
        grid = (M, N)
        _max_dim1_sigmoid_kernel[grid](x, out, M, K, N, R, CB, HB)
        return out
