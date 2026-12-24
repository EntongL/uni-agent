import torch
import triton
import triton.language as tl


@triton.jit
def _mean_mul_kernel(X, OUT, multiplier,
                     M, K, N,
                     BLOCK_N: tl.constexpr):
    """
    X has shape (M, K, N). Compute mean over dim=1 (K dim), output shape (M, 1, N).
    Each program handles one (m, n_block) tile.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_N,), dtype=X.dtype.element_ty)

    for k in tl.range(0, K):
        x_ptr = X + (pid_m * K + k) * N + offs_n
        x_vals = tl.load(x_ptr, mask=mask_n)
        acc += x_vals

    mean_vals = acc / K.to(X.dtype.element_ty)
    out_vals = mean_vals * multiplier

    out_ptr = OUT + pid_m * N + offs_n
    tl.store(out_ptr, out_vals, mask=mask_n)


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

        # Reshape to 3D: (D0, D1, N)
        x_3d = x.reshape(D0, D1, N)

        M = D0
        K = D1

        out_3d = torch.empty((M, N), dtype=x.dtype, device=x.device)

        # Choose block size for N dimension
        BLOCK_N = min(triton.next_power_of_2(N), 1024)

        # Grid: (M, cdiv(N, BLOCK_N))
        grid = (M, triton.cdiv(N, BLOCK_N))

        _mean_mul_kernel[grid](x_3d, out_3d, self.multiplier,
                               M, K, N,
                               BLOCK_N=BLOCK_N)

        # Reshape output to (D0, 1, D2, D3)
        out = out_3d.reshape(D0, 1, D2, D3)
        return out
