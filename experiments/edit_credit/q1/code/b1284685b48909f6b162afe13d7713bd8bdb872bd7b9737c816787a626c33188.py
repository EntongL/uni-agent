import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_kernel(x_ptr, out_ptr, M, K, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # x shape (M, K); N = K // 2; out shape (M, N)
    # out[i, j] = x[i, j] * sigmoid(x[i, j + N])
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    m_mask = offs_m < M
    n_mask = offs_n < N

    # element a: x[:, :N]
    a_ptr = x_ptr + offs_m[:, None] * K + offs_n[None, :]
    # element b: x[:, N:]
    b_ptr = x_ptr + offs_m[:, None] * K + (offs_n[None, :] + N)

    a = tl.load(a_ptr, mask=m_mask[:, None] & n_mask[None, :])
    b = tl.load(b_ptr, mask=m_mask[:, None] & n_mask[None, :])

    result = a * tl.sigmoid(b)

    out_ptr_ = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptr_, result, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.glu = nn.GLU(dim=1)
        self.params = nn.ParameterDict(
            {
                "weight": nn.Parameter(torch.randn(in_features, out_features)),
                "bias": nn.Parameter(torch.randn(bias_shape)),
            }
        )
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = K // 2

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = 32
        BLOCK_N = 32

        grid_m = (M + BLOCK_M - 1) // BLOCK_M
        grid_n = (N + BLOCK_N - 1) // BLOCK_N

        _glu_kernel[(grid_m, grid_n)](
            x, out, M, K, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N
        )

        return out
