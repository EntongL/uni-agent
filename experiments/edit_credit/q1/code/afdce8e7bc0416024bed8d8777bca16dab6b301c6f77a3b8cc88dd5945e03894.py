import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(
    x_ptr, t1_ptr, t2_ptr, out_ptr,
    N_in, N_t1, N_t2, C_out, D,
    BLOCK: tl.constexpr,
):
    # x: [B, N_in, D]
    # out: [B, C_out, D]
    # layout: [0, N_in) -> x/divisor ; [N_in, N_in+N_t1) -> t1 ; rest -> t2
    b = tl.program_id(0)
    d0 = tl.program_id(1)
    d = d0 * BLOCK + tl.arange(0, BLOCK)
    dmask = d < D

    # region 1: scaled input
    c = tl.arange(0, BLOCK)
    for start in range(0, N_in, BLOCK):
        ci = start + c
        cmask = ci < N_in
        vals = tl.load(x_ptr + b * N_in * D + ci[:, None] * D + d[None, :],
                       mask=cmask[:, None] & dmask[None, :], other=0.0)
        tl.store(out_ptr + b * C_out * D + ci[:, None] * D + d[None, :],
                 vals, mask=cmask[:, None] & dmask[None, :])

    # region 2: tensor1 (broadcast over [N_t1, D])
    for start in range(0, N_t1, BLOCK):
        ci = start + c
        cmask = ci < N_t1
        vals = tl.load(t1_ptr + ci[:, None] * D + d[None, :],
                       mask=cmask[:, None] & dmask[None, :], other=0.0)
        tl.store(out_ptr + b * C_out * D + (N_in + ci[:, None]) * D + d[None, :],
                 vals, mask=cmask[:, None] & dmask[None, :])

    # region 3: tensor2 (broadcast over N_t2, D)
    n2_start = N_in + N_t1
    for start in range(0, N_t2, BLOCK):
        ci = start + c
        cmask = ci < N_t2
        vals = tl.load(t2_ptr + ci[:, None] * D + d[None, :],
                       mask=cmask[:, None] & dmask[None, :], other=0.0)
        tl.store(out_ptr + b * C_out * D + (n2_start + ci[:, None]) * D + d[None, :],
                 vals, mask=cmask[:, None] & dmask[None, :])


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor

    def forward(self, x):
        B, N_in, D = x.shape
        C_out = self.channels
        N_t1 = self.tensor1.shape[0]
        N_t2 = self.tensor2.shape[0]
        out = torch.empty((B, C_out, D), device=x.device, dtype=x.dtype)
        # pre-scale x in place-free: pass divisor into kernel via multiply
        x_scaled = x / self.divisor
        BLOCK = 128
        grid = (B, (D + BLOCK - 1) // BLOCK)
        _div_cat_kernel[grid](
            x_scaled, self.tensor1, self.tensor2, out,
            N_in, N_t1, N_t2, C_out, D,
            BLOCK=BLOCK,
        )
        return out
