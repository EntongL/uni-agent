import torch
import triton
import triton.language as tl


@triton.jit
def _fused_linear_clamp_softmax(
    X_ptr, W_ptr, B_ptr, Out_ptr,
    M, N, K,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)

    k_idx = tl.arange(0, BLOCK_K)
    n_idx = tl.arange(0, BLOCK_N)

    # Load x row: (BLOCK_K,)
    x_row = tl.load(X_ptr + pid_m * K + k_idx)

    # Load W tile: (BLOCK_N, BLOCK_K)
    w_tile = tl.load(W_ptr + n_idx[:, None] * K + k_idx[None, :])

    # Compute dot product for each output neuron: (BLOCK_N,)
    dots = tl.sum(x_row[None, :] * w_tile, axis=1)

    # Add bias
    b = tl.load(B_ptr + n_idx)
    dots = dots + b

    # Clamp to [-1, 1]
    dots = tl.maximum(tl.minimum(dots, 1.0), -1.0)

    # Softmax over N dimension (axis=0 of the 1D vector)
    dmax = tl.max(dots, axis=0)
    e = tl.exp(dots - dmax)
    dsum = tl.sum(e, axis=0)
    sm = e / dsum

    # Store output row
    tl.store(Out_ptr + pid_m * N + n_idx, sm)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.linear = torch.nn.Linear(input_size, hidden_size)
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x):
        M, K = x.shape
        N = self.hidden_size

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_N = triton.next_power_of_2(N)
        BLOCK_K = triton.next_power_of_2(K)

        grid = (M,)
        _fused_linear_clamp_softmax[grid](
            x, self.linear.weight, self.linear.bias, out,
            M, N, K,
            BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
