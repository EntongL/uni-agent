import torch
import triton
import triton.language as tl


@triton.jit
def _linear_abs_polar_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        k_mask = offs_k < K
        x = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        # w is [N, K]
        w = tl.load(w_ptr + offs_n[:, None] * K + offs_k[None, :],
                    mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        acc += tl.dot(x, tl.trans(w))

    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    y = acc + bias[None, :]
    mag = tl.abs(y)
    ang = y
    # polar: out = mag * (cos(ang) + i * sin(ang))
    real = mag * tl.cos(ang)
    imag = mag * tl.sin(ang)
    out_off = (offs_m[:, None] * N + offs_n[None, :])
    mask = m_mask[:, None] & n_mask[None, :]
    # complex64: real at [2*i], imag at [2*i+1]
    tl.store(out_ptr + 2 * out_off, real, mask=mask)
    tl.store(out_ptr + 2 * out_off + 1, imag, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = torch.nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.linear.weight
        b = self.linear.bias
        M = x.shape[0]
        N = self.out_features
        K = self.in_features
        out = torch.empty((M, N), device=x.device, dtype=torch.complex64)
        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 16
        grid = (((M + BLOCK_M - 1) // BLOCK_M) * ((N + BLOCK_N - 1) // BLOCK_N),)
        _linear_abs_polar_kernel[grid](
            x, w, b, out, M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
