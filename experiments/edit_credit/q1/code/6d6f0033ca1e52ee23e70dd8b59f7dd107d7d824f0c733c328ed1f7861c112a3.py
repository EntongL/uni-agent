import torch
import triton
import triton.language as tl


@triton.jit
def _fused_linear_clamp_softmax(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)

    k_offsets = tl.arange(0, BLOCK_K)
    n_offsets = tl.arange(0, BLOCK_N)

    # Load x row: (BLOCK_K,)
    x_row = tl.load(x_ptr + pid_m * K + k_offsets)

    # Load W tile: (BLOCK_N, BLOCK_K), W shape is (N, K)
    w_tile = tl.load(w_ptr + n_offsets[:, None] * K + k_offsets[None, :])

    # scores[j] = sum_k x_row[k] * w_tile[j, k]
    scores = tl.sum(x_row[None, :] * w_tile, axis=1)  # (BLOCK_N,)

    # Add bias
    bias = tl.load(b_ptr + n_offsets)
    scores = scores + bias

    # Clamp to [-1, 1]
    scores = tl.maximum(scores, -1.0)
    scores = tl.minimum(scores, 1.0)

    # Softmax over N dimension
    max_s = tl.max(scores, axis=0)
    e = tl.exp(scores - max_s)
    sum_e = tl.sum(e, axis=0)
    result = e / sum_e

    tl.store(out_ptr + pid_m * N + n_offsets, result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.linear = torch.nn.Linear(input_size, hidden_size)
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x):
        M, K = x.shape
        N = self.hidden_size

        w = self.linear.weight  # (N, K)
        b = self.linear.bias    # (N,)

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_N = triton.next_power_of_2(N)
        BLOCK_K = triton.next_power_of_2(K)

        _fused_linear_clamp_softmax[(M,)](
            x, w, b, out,
            M, N, K,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )

        return out
