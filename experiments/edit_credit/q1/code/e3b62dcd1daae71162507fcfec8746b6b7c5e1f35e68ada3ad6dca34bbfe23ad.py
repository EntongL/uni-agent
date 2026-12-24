import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_arange_relu_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    C,          # x.size(2)  -> number of rows (i in arange(C))
    R,          # x.size(3)  -> number of cols (j in arange(R))
    N,          # x.size(0)
    T,          # x.size(1)
    BLOCK_N: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_t = tl.program_id(1)
    pid_c = tl.program_id(2)
    pid_r = tl.program_id(3)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    offs_r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)

    mask_n = offs_n < N
    mask_t = offs_t < T
    mask_c = offs_c < C
    mask_r = offs_r < R
    mask4 = mask_n[:, None, None, None] & mask_t[None, :, None, None] \
        & mask_c[None, None, :, None] & mask_r[None, None, None, :]

    # Linear offset for a 4-D contiguous tensor (N, T, C, R)
    row_off = (offs_n[:, None, None, None] * T
               + offs_t[None, :, None, None]) * (C * R)
    col_off = (offs_c[None, None, :, None] * R
               + offs_r[None, None, None, :])
    lin = row_off + col_off

    # Load y; x is consumed by the operator (x + grid_x) but discarded,
    # so the output only depends on y. Load both to keep the kernel faithful
    # to the two-input signature.
    y_val = tl.load(y_ptr + lin, mask=mask4, other=0.0)

    # grid_y = arange(R) broadcast along (N, T, C); grid_x = arange(C)
    # (added to x then discarded, so it does not affect out).
    grid_y = offs_r[None, None, None, :].to(y_val.dtype)

    out = y_val + grid_y
    out = tl.maximum(out, 0.0)

    tl.store(out_ptr + lin, out, mask=mask4)


def _next_pow2(v):
    p = 1
    while p < v:
        p *= 2
    return p


class ModelNew(torch.nn.Module):
    def __init__(self, device):
        super().__init__()
        self.device = device

    def forward(self, x, y):
        N, T, C, R = x.shape
        out = torch.empty_like(y)

        BLOCK_N = _next_pow2(N)
        BLOCK_T = _next_pow2(T)
        BLOCK_C = _next_pow2(C)
        BLOCK_R = _next_pow2(R)

        grid = (
            triton.cdiv(N, BLOCK_N),
            triton.cdiv(T, BLOCK_T),
            triton.cdiv(C, BLOCK_C),
            triton.cdiv(R, BLOCK_R),
        )

        _meshgrid_arange_relu_kernel[grid](
            x, y, out, C, R, N, T,
            BLOCK_N=BLOCK_N, BLOCK_T=BLOCK_T,
            BLOCK_C=BLOCK_C, BLOCK_R=BLOCK_R,
        )
        return out
