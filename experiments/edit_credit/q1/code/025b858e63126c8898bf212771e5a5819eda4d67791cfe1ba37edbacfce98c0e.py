import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_gelu_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N,  # M=batch_size, N=input_features
    BK: tl.constexpr,
):
    # Each program handles one row of the output (one sample)
    pid = tl.program_id(0)
    m = pid

    # We compute out[n] = sum_k x[m,k] * W[n,k] + b[n] for all n
    # Process in chunks to stay within register limits
    # Load the entire x row into registers in chunks, accumulate per output element

    # Strategy: for each output n, compute dot product with x row
    # But that's N separate dot products of length N - too slow
    # Better: tile both dimensions

    # Use a 2D tile approach without tl.dot
    # Process output in chunks of 32, input in chunks of 32
    BN: tl.constexpr = 32

    for n_start in range(0, N, BN):
        n_off = n_start + tl.arange(0, BN)
        acc = tl.zeros((BN,), dtype=tl.float64)

        for k_start in range(0, N, BK):
            k_off = k_start + tl.arange(0, BK)
            # x[m, k]: [BK]
            x_chunk = tl.load(x_ptr + m * N + k_off).to(tl.float64)
            # W[n, k]: [BN, BK]
            w_chunk = tl.load(
                w_ptr + n_off[:, None] * N + k_off[None, :],
            ).to(tl.float64)
            # acc[n] += sum_k x_chunk[k] * w_chunk[n, k]
            acc += tl.sum(w_chunk * x_chunk[None, :], axis=1)

        # Add bias
        bias = tl.load(b_ptr + n_off).to(tl.float64)
        acc += bias

        # Convert back to float32 before activation
        acc32 = acc.to(tl.float32)

        # tanh
        t = tl.math.tanh(acc32)
        # gelu (erf-based, matching F.gelu default)
        gelu = 0.5 * t * (1.0 + tl.math.erf(t * 0.7071067811865476))

        # Store
        tl.store(out_ptr + m * N + n_off, gelu)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.linear = nn.Linear(input_features, input_features)

    def forward(self, x):
        out = torch.empty_like(x)
        M = x.shape[0]
        N = self.linear.in_features
        BK = 64
        grid = (M,)
        _linear_tanh_gelu_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            M, N, BK=BK,
        )
        return out
