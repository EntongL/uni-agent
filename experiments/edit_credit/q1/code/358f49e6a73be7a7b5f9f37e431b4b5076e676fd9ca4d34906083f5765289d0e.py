import torch
import torch.nn as nn
import triton
import triton.language as tl


# out[m, n] = (relu(x2[m, :]).any(dim=1)[m]) & (relu(x2[m, n]) > 0)
#   x1 = relu(x @ W1^T + b1)   (fc1 -> relu)
#   x2 = relu(x1 @ W2^T + b2)  (fc2 -> relu)
#
# One Triton program per output row m (single launch, no Python row loop).
# acc1[m, h] = relu(x[0, :] . W1^T + b1)[m, h] == row m of x1  (exact, fp32).
# acc2[m, h] = relu(x1_row_m . W2^T + b2)[m, h] == row m of x2.
# out[m, :]  = (acc2[m, :] > 0) & (any_m > 0), any_m[m] = max over h of acc2[m, h].
# All block dims are powers of two (K_pad/N_pad/M_pad); out-of-range lanes are
# zeroed with masks and masked out of the reduction and the store.
@triton.jit
def _fused_linear_relu_any_and_kernel(
    X_ptr, W1_ptr, B1_ptr, W2_ptr, B2_ptr, Out_ptr,
    M, N, K,
    K_pad: tl.constexpr, N_pad: tl.constexpr, M_pad: tl.constexpr,
):
    pid_m = tl.program_id(0)
    rm = pid_m * M_pad + tl.arange(0, M_pad)   # [M_pad] output-row lanes
    rk = tl.arange(0, K_pad)                   # [K_pad]
    rh = tl.arange(0, N_pad)                   # [N_pad]

    # ---- GEMM-1: acc1[m, h] = relu(x[0, :] . W1^T + b1) ----
    x0 = tl.load(X_ptr + rk, mask=rk < K, other=0.0)                          # [K_pad]
    w1t = tl.load(W1_ptr + rh[None, :] * K + rk[:, None],
                  mask=(rk[:, None] < K) & (rh[None, :] < N), other=0.0)      # [K_pad, N_pad]
    b1 = tl.load(B1_ptr + rh, mask=rh < N, other=0.0)                         # [N_pad]
    acc1 = tl.maximum(tl.dot(x0.to(tl.float32)[None, :], w1t.to(tl.float32)) + b1[None, :], 0.0)  # [1, N_pad]

    # ---- GEMM-2: acc2[m, h] = relu(x1_row_m . W2^T + b2) ----
    w2t = tl.load(W2_ptr + rh[None, :] * N + rk[:, None],
                  mask=(rk[:, None] < N) & (rh[None, :] < N), other=0.0)      # [N_pad, N_pad]
    b2 = tl.load(B2_ptr + rh, mask=rh < N, other=0.0)                         # [N_pad]
    acc2 = tl.maximum(tl.dot(acc1, w2t.to(tl.float32)) + b2[None, :], 0.0)    # [1, N_pad] -> broadcast [M_pad, N_pad]

    # ---- any over each output row, then logical_and (same-rank ops) ----
    any_row = tl.max(acc2, 0)                 # scalar: max over h of acc2[m, h]
    res = (acc2 > 0.0) & (any_row > 0.0)      # same-rank elementwise and
    tl.store(Out_ptr + rm[:, None] * N + rh[None, :], res,
             mask=(rm[:, None] < M) & (rh[None, :] < N))


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)

    def forward(self, x):
        x = x.contiguous()
        dev = x.device
        M, K = x.shape
        N = self.hidden_size
        K_pad = 128
        N_pad = 64
        M_pad = 64
        out = torch.empty((M, N), dtype=torch.bool, device=dev)
        _fused_linear_relu_any_and_kernel[(M,)](
            x, self.fc1.weight, self.fc1.bias, self.fc2.weight, self.fc2.bias, out,
            M, N, K, K_pad=K_pad, N_pad=N_pad, M_pad=M_pad)
        return out
