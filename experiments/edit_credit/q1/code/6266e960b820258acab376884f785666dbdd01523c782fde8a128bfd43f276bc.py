import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_kernel(X, Out,
                 M, N, K,
                 x_stride_m, x_stride_n,
                 o_stride_m, o_stride_n,
                 BLOCK_N: tl.constexpr,
                 BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    # Each program handles one (m, n) position, finds top-K along the last dim (size N)
    # Load the full row of size N
    offs_k = tl.arange(0, BLOCK_N)
    mask_k = offs_k < N

    x_ptr = X + pid_m * x_stride_m + pid_n * x_stride_n + offs_k
    x_vals = tl.load(x_ptr, mask=mask_k, other=float('-inf'))

    # We need to find top K values. K is small (5), N is 16.
    # Iteratively find max, record it, set to -inf, repeat K times.
    # Since K is a runtime value, we loop.
    for i in tl.range(0, K):
        # Find the max value
        cur_max = tl.max(x_vals)
        # Store it
        out_ptr = Out + pid_m * o_stride_m + pid_n * o_stride_n + i
        tl.store(out_ptr, cur_max)
        # Set all occurrences of cur_max to -inf (only one needed but safe)
        x_vals = tl.where(x_vals == cur_max, float('-inf'), x_vals)


class ModelNew(nn.Module):
    def __init__(self, dim=1, k=5):
        super().__init__()
        self.dim = dim
        self.k = k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_squeezed = torch.squeeze(x, dim=self.dim)
        k = self.k

        # x_squeezed shape: (..., N) where N is the last dim size
        # We want top-k along the last dimension
        N = x_squeezed.shape[-1]
        # Reshape to 2D: (M, N) where M = prod of all dims except last
        orig_shape = x_squeezed.shape
        M = x_squeezed.numel() // N
        x_2d = x_squeezed.reshape(M, N)

        out_shape = list(orig_shape[:-1]) + [k]
        out = torch.empty(out_shape, dtype=x_squeezed.dtype, device=x_squeezed.device)
        out_2d = out.reshape(M, k)

        BLOCK_N = triton.next_power_of_2(N)
        BLOCK_K = triton.next_power_of_2(k)

        grid = (M, 1)
        _topk_kernel[grid](
            x_2d, out_2d,
            M, N, k,
            N, 1,
            k, 1,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )

        return out
