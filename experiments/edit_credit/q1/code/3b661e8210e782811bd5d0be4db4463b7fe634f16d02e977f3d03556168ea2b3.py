import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gt_rot90_kernel(X, OUT, threshold,
                     B, N, M, P, Q,
                     BLOCK_Q: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)

    # X[b, m, q, n] -> OUT[b, M-1-m, n, q]
    p = M - 1 - pid_m
    b = pid_b
    m = pid_m
    n = pid_n

    base_x = X + b * N * M * P + m * P * Q + n
    base_o = OUT + b * M * N * P + p * N * P + n * P

    q = tl.arange(0, BLOCK_Q)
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

        BLOCK_Q = 16
        if Q > BLOCK_Q:
            BLOCK_Q = triton.next_power_of_2(Q)

        grid = (B, M, N)
        _gt_rot90_kernel[grid](t, out, threshold, B, N, M, P, Q,
                               BLOCK_Q=BLOCK_Q)
        return out
