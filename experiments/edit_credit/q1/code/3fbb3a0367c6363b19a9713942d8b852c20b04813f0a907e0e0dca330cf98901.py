import torch
import triton
import triton.language as tl


@triton.jit
def _tril_sign_kernel(X, Out, M, N,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    base = pid_b * M * N
    x_ptr = X + base + rm[:, None] * N + rn[None, :]

    mask = (rm[:, None] < M) & (rn[None, :] < N)
    val = tl.load(x_ptr, mask=mask, other=0.0)

    # keep lower triangle (incl diagonal), zero out strictly upper triangle
    keep = (rm[:, None] >= rn[None, :]) & mask
    val = tl.where(keep, val, 0.0)

    # sign: -1, 0, 1
    sgn = tl.where(val > 0, 1.0, tl.where(val < 0, -1.0, 0.0))

    o_ptr = Out + base + rm[:, None] * N + rn[None, :]
    tl.store(o_ptr, sgn.to(o_ptr.dtype.element_ty), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        orig_shape = x.shape
        x = x.contiguous()
        out = torch.empty_like(x)
        if x.dim() == 3:
            B, M, N = x.shape
        else:
            M, N = x.shape
            B = 1
        BLOCK_M = 16
        BLOCK_N = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N), B)
        _tril_sign_kernel[grid](x, out, M, N,
                                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out.view(orig_shape)
