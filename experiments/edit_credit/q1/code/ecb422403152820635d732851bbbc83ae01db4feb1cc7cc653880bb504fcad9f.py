import torch
import triton
import triton.language as tl


@triton.jit
def _linear_abs_polar_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                             in_features,
                             M, N,
                             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_m = pid // num_n
    pid_n = pid % num_n

    m_start = pid_m * BM
    n_start = pid_n * BN

    m_off = m_start + tl.arange(0, BM)
    n_off = n_start + tl.arange(0, BN)
    m_mask = m_off < M
    n_mask = n_off < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k_start in range(0, in_features, BK):
        k_off = k_start + tl.arange(0, BK)
        k_mask = k_off < in_features
        x_tile = tl.load(x_ptr + m_off[:, None] * in_features + k_off[None, :],
                         mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        w_tile = tl.load(w_ptr + n_off[:, None] * in_features + k_off[None, :],
                         mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        acc += tl.dot(x_tile, tl.trans(w_tile))

    bias = tl.load(b_ptr + n_off, mask=n_mask, other=0.0)
    result = acc + bias[None, :]
    result = tl.abs(result)

    # polar(r, r) = r * exp(i*r) => real = r*cos(r), imag = r*sin(r)
    real_part = result * tl.cos(result)
    imag_part = result * tl.sin(result)

    # out_ptr is a float32 buffer of shape (M, 2*N) where
    # out[m, 2*n] = real, out[m, 2*n+1] = imag
    # This matches complex64 memory layout (interleaved real, imag)
    out_offset = m_off[:, None] * (2 * N) + 2 * n_off[None, :]
    mask = m_mask[:, None] & n_mask[None, :]
    tl.store(out_ptr + out_offset, real_part, mask=mask)
    tl.store(out_ptr + out_offset + 1, imag_part, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = torch.nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        M = x.shape[0]
        N = self.out_features
        K = self.in_features

        x = x.contiguous()
        w = self.linear.weight.contiguous()
        b = self.linear.bias.contiguous()

        # Allocate a float32 buffer with twice the elements (for real+imag interleaved)
        buf = torch.empty((M, 2 * N), dtype=torch.float32, device=x.device)

        BM = 16
        BN = 16
        BK = 8
        grid = (((M + BM - 1) // BM) * ((N + BN - 1) // BN),)

        _linear_abs_polar_kernel[grid](
            x, w, b, buf,
            K,
            M, N,
            BM=BM, BN=BN, BK=BK,
        )

        # View as complex64: (M, 2*N) float32 -> (M, N) complex64
        out = buf.view(torch.complex64).reshape(M, N)
        return out
