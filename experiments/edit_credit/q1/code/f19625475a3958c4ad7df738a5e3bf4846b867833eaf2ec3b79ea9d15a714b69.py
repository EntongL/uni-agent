import torch
import triton
import triton.language as tl


# Reference operator (immutable reference.py):
#   grid_x[i,j] = i  for i in arange(C), grid_y[i,j] = j for j in arange(R)
#   out = x + grid_x          # computed, then discarded by the next line
#   out = y + grid_y
#   out = relu(out)
# Only x.shape (C = x.size(2), R = x.size(3)) and y drive the result, so the
# elementwise output is out[n,t,i,j] = relu(y[n,t,i,j] + j).  x is kept in the
# signature (and its shape drives the arange bounds) but does not reach out.
@triton.jit
def _meshgrid_arange_relu_kernel(
    y_ptr,
    out_ptr,
    C,          # number of "rows"  = x.size(2)  -> arange(C)
    R,          # number of "cols"  = x.size(3)  -> arange(R)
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
    mask4 = (
        mask_n[:, None, None, None]
        & mask_t[None, :, None, None]
        & mask_c[None, None, :, None]
        & mask_r[None, None, None, :]
    )

    # Linear offset for a contiguous 4-D tensor with shape (N, T, C, R).
    row_off = (offs_n[:, None, None, None] * T + offs_t[None, :, None, None]) * (C * R)
    col_off = offs_c[None, None, :, None] * R + offs_r[None, None, None, :]
    lin = row_off + col_off

    y_val = tl.load(y_ptr + lin, mask=mask4, other=0.0)

    # grid_y = arange(R) broadcast over (N, T, C).
    grid_y = offs_r[None, None, None, :].to(y_val.dtype)

    out = tl.maximum(y_val + grid_y, 0.0)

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
        # Shapes drive the arange bounds; y (and x's dtype, which matches y)
        # drives the output.  No explicit device/dtype literals are needed:
        # empty_like inherits both from y.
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
            y, out, C, R, N, T,
            BLOCK_N=BLOCK_N, BLOCK_T=BLOCK_T,
            BLOCK_C=BLOCK_C, BLOCK_R=BLOCK_R,
        )
        return out
