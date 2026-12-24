import torch
import triton
import triton.language as tl


@triton.jit
def _linear_abs_polar_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                             in_features, out_features,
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
        # x is (M, in_features); load (BM, BK)
        x_tile = tl.load(x_ptr + m_off[:, None] * in_features + k_off[None, :],
                         mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        # w is (out_features, in_features); load (BN, BK) then transpose
        w_tile = tl.load(w_ptr + n_off[:, None] * in_features + k_off[None, :],
                         mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        acc += tl.dot(x_tile, tl.trans(w_tile))

    # add bias
    bias = tl.load(b_ptr + n_off, mask=n_mask, other=0.0)
    result = acc + bias[None, :]

    # abs
    result = tl.abs(result)
    # polar(abs, abs) = abs * exp(i * abs) = (abs*cos(abs)) + i*(abs*sin(abs))
    # torch.polar(abs, abs) returns complex: real = abs*cos(abs), imag = abs*sin(abs)
    # But the reference returns a complex tensor. We need to store complex.
    # Store as complex64: real and imag interleaved or as complex pointer
    real_part = result * tl.cos(result)
    imag_part = result * tl.sin(result)

    # Store complex: out is complex64, layout (M, N)
    # complex64 in memory: real, imag pairs
    out_offset = m_off[:, None] * N + n_off[None, :]
    tl.store(out_ptr + out_offset, real_part.to(tl.complex64) + 1j * imag_part.to(tl.complex64),
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = torch.nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (M, in_features)
        M = x.shape[0]
        N = self.out_features
        K = self.in_features

        # Ensure contiguous
        x = x.contiguous()
        w = self.linear.weight.contiguous()  # (N, K)
        b = self.linear.bias.contiguous()    # (N,)

        out = torch.empty((M, N), dtype=torch.complex64, device=x.device)

        BM = 16
        BN = 16
        BK = 8
        grid = (tl.cdiv(M, BM) * tl.cdiv(N, BN),)

        _linear_abs_polar_kernel[grid](
            x, w, b, out,
            K, N,
            M, N,
            BM=BM, BN=BN, BK=BK,
        )

        return out
