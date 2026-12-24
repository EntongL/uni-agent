import torch
import torch.nn as nn
import triton
import triton.language as tl


# --------------------------- Linear (GEMM) in Triton ---------------------------
@triton.jit
def _linear_kernel(
    X, W, B, Y,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_ym, stride_yk,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < M
    n_mask = offs_n < N

    x_ptrs = X + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    w_ptrs = W + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        k_mask = offs_k < K
        a = tl.load(x_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(w_ptrs, mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        acc = tl.dot(a, b.T, acc)
        x_ptrs += BLOCK_K * stride_xk
        w_ptrs += BLOCK_K * stride_wk

    bias = tl.load(B + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    acc = acc + bias[None, :]

    y_ptrs = Y + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yk
    tl.store(y_ptrs, acc.to(Y.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])


# ------------------------- LayerNorm in Triton -------------------------
@triton.jit
def _layer_norm_kernel(
    X, Y,
    n_rows, n_cols, eps,
    BLOCK_COLS: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_COLS)
    mask = offs < n_cols

    x_ptr = X + row * n_cols
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    mean = tl.sum(x, axis=0) / n_cols
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / n_cols
    rstd = 1.0 / tl.sqrt(var + eps)

    y = xc * rstd
    y_ptr = Y + row * n_cols
    tl.store(y_ptr + offs, y.to(Y.dtype.element_ty), mask=mask)


def _linear(x, w, b):
    M, K = x.shape
    N = w.shape[0]
    y = torch.empty((M, N), dtype=x.dtype, device=x.device)
    BLOCK_M = 16
    BLOCK_N = 16
    BLOCK_K = 16
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    _linear_kernel[grid](
        x, w, b, y, M, N, K,
        x.stride(0), x.stride(1),
        w.stride(0), w.stride(1),
        y.stride(0), y.stride(1),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
    )
    return y


def _layer_norm(x, n_cols, eps, out):
    n_rows = x.shape[0]
    BLOCK_COLS = triton.next_power_of_2(n_cols)
    _layer_norm_kernel[(n_rows,)](x, out, n_rows, n_cols, eps, BLOCK_COLS=BLOCK_COLS)
    return out


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.num_layers = num_layers
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        # Store the Linear parameters as plain tensors (no nn module objects),
        # mirroring nn.Linear init exactly so forward matches the reference.
        self.w = nn.ParameterList()
        self.b = nn.ParameterList()
        for i in range(num_layers):
            in_dim = input_dim if i == 0 else hidden_dim
            w = torch.empty(hidden_dim, in_dim)
            b = torch.empty(hidden_dim)
            nn.init.kaiming_uniform_(w, a=5 ** 0.5)
            fan_in = in_dim
            bound = 1.0 / (fan_in ** 0.5)
            nn.init.uniform_(b, -bound, bound)
            self.w.append(nn.Parameter(w))
            self.b.append(nn.Parameter(b))

    def forward(self, x):
        eps = 1e-5
        for i in range(self.num_layers):
            x = _linear(x, self.w[i], self.b[i])
            n_cols = x.shape[-1]
            x = _layer_norm(x, n_cols, eps, torch.empty_like(x))
        return x


num_layers = 3
input_dim = 128
hidden_dim = 64


def get_inputs():
    return [torch.randn(64, input_dim)]


def get_init_inputs():
    return [num_layers, input_dim, hidden_dim]
