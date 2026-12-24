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

    c_offsets = tl.arange(0, C)
    h_offsets = tl.arange(0, HN)

    # X shape: (M, C, HN, WN), contiguous
    # element x[b, c, h, w] at offset: b*C*HN*WN + c*HN*WN + h*WN + w
    x_ptrs = X_ptr + pid_m * C * HN_WN + c_offsets[:, None] * HN_WN + h_offsets[None, :] * WN + pid_w
    x_tile = tl.load(x_ptrs)  # shape (C, HN)

    # prod over channels (axis 0)
    p = tl.prod(x_tile, axis=0)  # shape (HN,)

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
