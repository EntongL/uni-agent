import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gt_rot90_kernel(X, OUT, threshold,
                     N, M, P, Q,
                     BLOCK_N: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)

    # torch.rot90(mask, k=1, dims=(1,2)):  OUT[b, m, n, q] = X[b, q, M-1-n, m]
    b = pid_b
    m = pid_m
    n = pid_n

    n_off = N - 1 - n
    base_x = X + b * N * M * P + m * Q + n_off * Q
    base_o = OUT + b * M * N * P + m * N * P + n * P

    q = tl.arange(0, BLOCK_N)
    qm = q < Q
    x = tl.load(base_x + q * Q, mask=qm, other=0.0)
    gtv = x > threshold
    tl.store(base_o + q, gtv, mask=qm)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = nn.Parameter(torch.randn(*tensor_shape))

    def forward(self, threshold=0.0):
        t = self.tensor
        B, N, M, P = t.shape
        Q = M  # rot90 on dims (1,2): output shape (B, M, N, P)
        out = torch.empty((B, M, N, P), dtype=torch.bool, device=t.device)

        BLOCK_N = 16
        if Q > BLOCK_N:
            BLOCK_N = triton.next_power_of_2(Q)

        grid = (B, M, N)
        _gt_rot90_kernel[grid](t, out, threshold, N, M, P, Q,
                               BLOCK_N=BLOCK_N)
        return out
