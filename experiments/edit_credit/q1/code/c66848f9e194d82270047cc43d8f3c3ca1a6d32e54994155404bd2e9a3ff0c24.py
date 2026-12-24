import torch
import triton
import triton.language as tl


@triton.jit
def _mean_mul_2d_kernel(X, OUT, multiplier,
                        M, K, N,
                        BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr):
    """
    X has shape (M, K, N). Compute mean over dim=1 (K dim), output shape (M, N).
    Each program handles one m index and a block of N.
    Loads a 2D tile of (BLOCK_K, BLOCK_N) and reduces over K.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_k = tl.arange(0, BLOCK_K)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    # 2D pointer: X[m, k, n] for k in [0, BLOCK_K), n in block
    # Shape: (BLOCK_K, BLOCK_N)
    x_ptrs = X + (pid_m * K + offs_k[:, None]) * N + offs_n[None, :]
    mask = (offs_k[:, None] < K) & (offs_n[None, :] < N)

    x_tile = tl.load(x_ptrs, mask=mask, other=0.0)

    # Reduce over K dimension (axis 0)
    sum_vals = tl.sum(x_tile, axis=0)  # shape (BLOCK_N,)
    mean_vals = sum_vals / K.to(X.dtype.element_ty)
    out_vals = mean_vals * multiplier

    out_ptrs = OUT + pid_m * N + offs_n
    tl.store(out_ptrs, out_vals, mask=(offs_n < N))


class ModelNew(torch.nn.Module):
    def __init__(self, multiplier):
        super(ModelNew, self).__init__()
        self.multiplier = multiplier

    def forward(self, x):
        # x shape: (D0, D1, D2, D3) e.g. (10, 3, 5, 5)
        # mean over dim=1 with keepdim=True -> (D0, 1, D2, D3)
        # Then multiply by self.multiplier

        shape = x.shape
        D0, D1, D2, D3 = shape[0], shape[1], shape[2], shape[3]
        N = D2 * D3
        M = D0
        K = D1

        # Reshape to 3D: (D0, D1, N)
        x_3d = x.reshape(D0, D1, N)

        out_2d = torch.empty((M, N), dtype=x.dtype, device=x.device)

        BLOCK_K = triton.next_power_of_2(K)
        BLOCK_N = min(triton.next_power_of_2(N), 1024)

        grid = (M, triton.cdiv(N, BLOCK_N))

        _mean_mul_2d_kernel[grid](x_3d, out_2d, self.multiplier,
                                  M, K, N,
                                  BLOCK_K=BLOCK_K, BLOCK_N=BLOCK_N)

        out = out_2d.reshape(D0, 1, D2, D3)
        return out
