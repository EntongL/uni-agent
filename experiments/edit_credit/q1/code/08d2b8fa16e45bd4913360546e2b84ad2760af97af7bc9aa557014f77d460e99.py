import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_gelu_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N,  # M=batch_size, N=input_features
    BN: tl.constexpr, BK: tl.constexpr,
):
    # Each program handles one row of the output (one sample)
    # and computes all BN output features for that row
    pid = tl.program_id(0)
    # pid is the row index (m)
    m = pid

    # Load x row: [N] elements, do it in chunks of BK
    # We need to compute: out[n] = sum_k x[m,k] * W[n,k] + b[n]
    # for all n in [0, N)

    # Process output features in chunks of BN
    for n_start in range(0, N, BN):
        n_off = n_start + tl.arange(0, BN)

        # Accumulator for this chunk of output features
        acc = tl.zeros((BN,), dtype=tl.float32)

        # Load x row in chunks and multiply with W columns
        for k_start in range(0, N, BK):
            k_off = k_start + tl.arange(0, BK)
            # x[m, k]: [BK]
            x_chunk = tl.load(x_ptr + m * N + k_off).to(tl.float32)
            # W[n, k] for n in [n_start, n_start+BN), k in [k_start, k_start+BK)
            # W is [N, N] row-major: W[n, k] is at W_ptr + n * N + k
            w_chunk = tl.load(
                w_ptr + n_off[:, None] * N + k_off[None, :],
            ).to(tl.float32)  # [BN, BK]
            # acc[n] += sum_k x_chunk[k] * w_chunk[n, k]
            acc += tl.sum(w_chunk * x_chunk[None, :], axis=1)

        # Add bias
        bias = tl.load(b_ptr + n_off).to(tl.float32)
        acc += bias

        # tanh
        t = tl.math.tanh(acc)
        # gelu (erf-based)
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
        BN = 128
        BK = 128
        grid = (M,)
        _linear_tanh_gelu_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            M, N, BN=BN, BK=BK,
        )
        return out
