import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_diag_kernel(x_ptr, out_ptr, M, N,
                          BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = rm < M
    mask_n = rn < N
    mask2d = mask_m[:, None] & mask_n[None, :]
    offs = rm[:, None] * N + rn[None, :]
    x = tl.load(x_ptr + offs, mask=mask2d, other=0.0)
    neginf = tl.cast(-float("inf"), x.dtype)
    isneginf = (x == neginf)
    isdiag = rm[:, None] == rn[None, :]
    out = tl.where(isdiag, isneginf, 0.0)
    tl.store(out_ptr + offs, out, mask=mask2d)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = torch.nn.Parameter(torch.tensor(torch.full(tensor_shape, float("-inf"))))

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_M = 16
        BLOCK_N = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _isneginf_diag_kernel[grid](x, out, M, N,
                                    BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
