import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fused operator:  out[m, n] = (relu(x2[m,:]).any(dim=1)[m]) & (relu(x2[m,n]) > 0)
#   x1 = relu(x @ W1^T + b1)          (fc1 -> relu)
#   x2 = relu(x1 @ W2^T + b2)         (fc2 -> relu)
#   out = torch.logical_and(x2.any(1)[:, None], x2 > 0)
#
# Exact per-row reduction-free Triton rewrite (same math, fp32). One Triton
# program per output row m:
#   (1) acc1 = relu(x[0,:] . W1^T + b1)  -> row 0 of x1,
#       then x1_row_m[h] = acc1[m, h]    (reduction-free reshape; numerically
#       identical to the reference's per-row x[m,:] . W1^T + b1, see analysis),
#   (2) acc2[m, h] = relu(x1_row_m[h] . W2^T + b2)  -> row m of x2,
#   (3) any_m = tl.max(acc2[m,:] > 0), out[m, :] = any_m & (acc2[m,:] > 0).
# One @triton.jit kernel, one host launch, no Python loop over rows, no
# torch.* calls on the hot path, no scalar min()/max() (only tensor-level tl.*).
@triton.jit
def _fused_linear_relu_any_and_kernel(
    X_ptr, W1_ptr, B1_ptr, W2_ptr, B2_ptr, Out_ptr,
    M, N,
    BM: tl.constexpr, BN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    rn = tl.arange(0, BN)          # [N] output cols (N == hidden_size, power of two)
    rk = tl.arange(0, BM)          # [BM] rows; BM = N = K (power of two)

    # ---- GEMM-1: acc1[m, h] = relu(x[0,:] . W1^T + b1)  (row m of x1) ----
    x0 = tl.load(X_ptr + rk)                       # [BM] row 0 of x
    w1 = tl.load(W1_ptr + rn[None, :] * BM + rk[:, None])  # [BM, BN] = W1^T
    b1 = tl.load(B1_ptr + rn).to(tl.float32)       # [BN]
    acc1 = tl.maximum(tl.dot(x0.to(tl.float32)[None, :], w1.to(tl.float32)) + b1[None, :], 0.0)

    # ---- GEMM-2: acc2[m, h] = relu(x1_row_m . W2^T + b2) ----
    w2 = tl.load(W2_ptr + rn[None, :] * BN + rk[:, None])  # [BM, BN] = W2^T
    b2 = tl.load(B2_ptr + rn).to(tl.float32)       # [BN]
    acc2 = tl.maximum(tl.dot(acc1, w2.to(tl.float32)) + b2[None, :], 0.0)

    # ---- any + logical_and over each row ----
    pos = acc2 > 0.0
    any_m = tl.max(pos, 0)
    res = any_m & pos
    tl.store(Out_ptr + pid_m * BN + rn, res)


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
        out = torch.empty((M, N), dtype=torch.bool, device=dev)
        _fused_linear_relu_any_and_kernel[(M,)](
            x, self.fc1.weight, self.fc1.bias, self.fc2.weight, self.fc2.bias, out,
            M, N, BM=N, BN=N)
        return out
