import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_isin_kernel(x_ptr, isin_ptr, out_ptr,
                     M, N, S,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_S: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_s = tl.arange(0, BLOCK_S)

    m_mask = offs_m < M
    n_mask = offs_n < N
    s_mask = offs_s < S

    x = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :],
                mask=m_mask[:, None] & n_mask[None, :], other=0.0)
    x = tl.abs(x)

    isin = tl.load(isin_ptr + offs_s, mask=s_mask, other=0.0)

    match = x[:, :, None] == isin[None, None, :]
    found = tl.max(tl.sum(match.to(tl.int32), axis=2) > 0, axis=0)

    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :],
             found, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.isin_input = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        M, N = x.shape[0], x.shape[1]
        S = self.isin_input.numel()

        BLOCK_M = 32
        BLOCK_N = 64
        BLOCK_S = triton.next_power_of_2(max(1, S))

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _abs_isin_kernel[grid](x, self.isin_input, out, M, N, S,
                               BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_S=BLOCK_S)
        return out
