import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_sigmoid_cosine_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Each program computes one output element (m, n) of the linear layer,
    # applies sigmoid, then computes cosine similarity of the resulting vector
    # with itself (which is 1.0 for a non-zero vector).
    pid = tl.program_id(0)
    m = pid // N
    n = pid % N

    # Compute dot product: sum over k of x[m, k] * w[n, k]
    acc = tl.zeros((), dtype=tl.float32)
    for k_start in range(0, K, BLOCK_K):
        k_offsets = k_start + tl.arange(0, BLOCK_K)
        k_mask = k_offsets < K
        x_vals = tl.load(x_ptr + m * K + k_offsets, mask=k_mask, other=0.0)
        w_vals = tl.load(w_ptr + n * K + k_offsets, mask=k_mask, other=0.0)
        acc += tl.sum(x_vals * w_vals)

    # Add bias
    b_val = tl.load(b_ptr + n)
    result = acc + b_val

    # Sigmoid
    sig = tl.sigmoid(result)

    # Cosine similarity of x with itself: dot(x, x) / (norm(x) * norm(x)) = 1
    # For a single element vector, cosine_similarity(x, x) = 1.0 (if x != 0)
    # But the reference computes F.cosine_similarity(x, x) where x is the full
    # output tensor of shape (M, N). This computes per-row cosine similarity.
    # Actually, F.cosine_similarity(x, x) with default dim=1 computes
    # cosine similarity along dim 1 for each row.
    # For a vector v, cosine_similarity(v, v) = dot(v,v) / (||v|| * ||v||) = 1
    # So the result is always 1.0 for each row (as long as the row is non-zero).
    # But we need to compute it properly in case of edge cases.
    # Since we're computing element-wise, we need the full row to compute
    # cosine similarity. Let's restructure: compute the full output first,
    # then compute cosine similarity per row.

    # Store the sigmoid output for now; we'll handle cosine similarity separately
    tl.store(out_ptr + m * N + n, sig)


@triton.jit
def _cosine_similarity_kernel(
    x_ptr, out_ptr,
    M, N,
    BLOCK_N: tl.constexpr,
):
    # Compute F.cosine_similarity(x, x) along dim=1 for each row
    # result[m] = dot(x[m,:], x[m,:]) / (||x[m,:]|| * ||x[m,:]||)
    m = tl.program_id(0)

    acc_dot = tl.zeros((), dtype=tl.float32)
    for n_start in range(0, N, BLOCK_N):
        n_offsets = n_start + tl.arange(0, BLOCK_N)
        n_mask = n_offsets < N
        vals = tl.load(x_ptr + m * N + n_offsets, mask=n_mask, other=0.0)
        acc_dot += tl.sum(vals * vals)

    # cosine_similarity(v, v) = dot(v,v) / (sqrt(dot(v,v)) * sqrt(dot(v,v))) = 1
    # But to be safe and match PyTorch exactly:
    norm = tl.sqrt(acc_dot)
    if norm > 0:
        result = acc_dot / (norm * norm)
    else:
        result = 0.0

    tl.store(out_ptr + m, result)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        M = x.shape[0]
        K = self.input_dim
        N = self.hidden_dim

        # Get weight and bias from the linear layer
        w = self.fc1.weight  # shape (N, K)
        b = self.fc1.bias    # shape (N,)

        # Ensure contiguous
        x = x.contiguous()
        w = w.contiguous()
        b = b.contiguous()

        # Step 1: Compute linear + sigmoid
        sig_out = torch.empty((M, N), dtype=torch.float32, device=x.device)

        BLOCK_K = 32
        grid1 = (M * N,)
        _linear_sigmoid_cosine_kernel[grid1](
            x, w, b, sig_out,
            M, N, K,
            BLOCK_M=1,
            BLOCK_N=1,
            BLOCK_K=BLOCK_K,
        )

        # Step 2: Compute cosine similarity along dim=1
        result = torch.empty((M,), dtype=torch.float32, device=x.device)
        BLOCK_N = 64
        grid2 = (M,)
        _cosine_similarity_kernel[grid2](
            sig_out, result,
            M, N,
            BLOCK_N=BLOCK_N,
        )

        return result
