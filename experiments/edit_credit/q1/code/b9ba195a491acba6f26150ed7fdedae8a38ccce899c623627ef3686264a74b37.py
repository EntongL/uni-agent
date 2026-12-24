import torch
import triton
import triton.language as tl


@triton.jit
def _prod_cumsum_kernel(X_ptr, OUT_ptr,
                        HN_WN,
                        C: tl.constexpr,
                        HN: tl.constexpr,
                        WN: tl.constexpr):
    pid_m = tl.program_id(0)  # batch index
    pid_w = tl.program_id(1)  # width index

    h_offsets = tl.arange(0, HN)

    # X shape: (M, C, HN, WN), contiguous
    # element x[b, c, h, w] at offset: b*C*HN*WN + c*HN*WN + h*WN + w
    # Load channel 0
    base = X_ptr + pid_m * C * HN_WN + pid_w
    p = tl.load(base + h_offsets * WN)  # shape (HN,), channel 0

    # Multiply in remaining channels using static_range (unrolled at compile time)
    for c in tl.static_range(1, C):
        xc = tl.load(base + c * HN_WN + h_offsets * WN)
        p = p * xc

    # inclusive cumsum over height
    cs = tl.cumsum(p, axis=0)  # shape (HN,)

    # OUT shape: (M, 1, HN, WN), contiguous
    # element out[b, 0, h, w] at offset: b*HN*WN + h*WN + w
    out_ptrs = OUT_ptr + pid_m * HN_WN + h_offsets * WN + pid_w
    tl.store(out_ptrs, cs)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        M, C, HN, WN = x.shape
        OUT = torch.empty((M, 1, HN, WN), dtype=x.dtype, device=x.device)
        grid = (M, WN)
        _prod_cumsum_kernel[grid](
            x, OUT,
            HN * WN,
            C=C, HN=HN, WN=WN,
        )
        return OUT
