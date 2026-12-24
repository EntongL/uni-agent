import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_kernel(
    A_ptr, W_ptr, B_ptr, C_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # C[M, N] = A[M, K] @ W[N, K]^T + B[N]
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)

    a_ptrs = A_ptr + rm[:, None] * K + tl.arange(0, BK)[None, :]
    w_ptrs = W_ptr + rn[None, :] * K + tl.arange(0, BK)[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs)
        w = tl.load(w_ptrs)
        acc += tl.dot(a, w)
        a_ptrs += BK
        w_ptrs += BK

    bias = tl.load(B_ptr + rn).to(tl.float32)
    acc += bias[None, :]

    c_ptrs = C_ptr + rm[:, None] * N + rn[None, :]
    tl.store(c_ptrs, acc.to(C_ptr.dtype.element_ty))


@triton.jit
def _layernorm_kernel(
    X_ptr, Y_ptr,
    R, N, eps,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N

    x = tl.load(X_ptr + row * N + offs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / N
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)

    y = xc * rstd
    tl.store(Y_ptr + row * N + offs, y.to(Y_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim)
             for i in range(num_layers)}
        )
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.input_dim = input_dim

    def _gemm(self, x, layer):
        W = layer.weight          # [N, K]
        B = layer.bias            # [N]
        M = x.shape[0]
        K = x.shape[1]
        N = W.shape[0]
        x = x.contiguous()
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)

        BM = min(128, max(16, triton.next_power_of_2(M)))
        BN = min(128, max(16, triton.next_power_of_2(N)))
        BK = min(64, max(16, triton.next_power_of_2(K)))

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _gemm_kernel[grid](
            x, W, B, out, M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out

    def _layernorm(self, x):
        R = x.shape[0]
        N = x.shape[1]
        x = x.contiguous()
        out = torch.empty_like(x)
        BLOCK = max(16, triton.next_power_of_2(N))
        _layernorm_kernel[(R,)](x, out, R, N, 1e-5, BLOCK=BLOCK)
        return out

    def forward(self, x):
        for layer in self.layers.values():
            x = self._gemm(x, layer)
            x = self._layernorm(x)
        return x


num_layers = 3
input_dim = 128
hidden_dim = 64


def get_inputs():
    return [torch.randn(64, input_dim)]


def get_init_inputs():
    return [num_layers, input_dim, hidden_dim]
