import torch
import triton
import triton.language as tl


@triton.jit
def _triu_ne_kernel(x_ptr, out_ptr, M, N, offset, ne_val,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]
    # triu: keep element if col - row >= offset  =>  n - m >= offset
    triu_mask = (offs_n[None, :] - offs_m[:, None]) >= offset
    x = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
    # torch.triu zeros out the strict lower triangle
    x_triu = tl.where(triu_mask, x, 0.0)
    result = x_triu != ne_val
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, triu_offset, ne_comparison_value):
        super(ModelNew, self).__init__()
        self.triu_offset = triu_offset
        self.ne_comparison_value = ne_comparison_value

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M, N), dtype=torch.bool, device=x.device)
        BLOCK_M = 32
        BLOCK_N = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _triu_ne_kernel[grid](
            x, out, M, N, self.triu_offset, self.ne_comparison_value,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
