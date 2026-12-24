import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_gemm_ln_kernel(
    A_ptr, W_ptr, B_ptr, Y_ptr,
    M, N, K,
    eps,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # Fused: C = A[M,K] @ W[N,K]^T + B[N]; Y = layer_norm(C, N)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    m_mask = rm < M
    n_mask = rn < N

    a_ptrs = A_ptr + rm[:, None] * K + tl.arange(0, BK)[None, :]
    w_ptrs = W_ptr + rn[None, :] * K + tl.arange(0, BK)[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
        w = tl.load(w_ptrs, mask=n_mask[None, :], other=0.0)
        acc += tl.dot(a, w)
        a_ptrs += BK
        w_ptrs += BK

    bias = tl.load(B_ptr + rn, mask=n_mask, other=0.0).to(tl.float32)
    acc += bias[None, :]

    # LayerNorm over N (full width fits in one block)
    mean = tl.sum(acc, axis=1) / N
    xc = acc - mean[:, None]
    var = tl.sum(xc * xc, axis=1) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    y = xc * rstd[:, None]

    y_ptrs = Y_ptr + rm[:, None] * N + rn[None, :]
    tl.store(y_ptrs, y.to(Y_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])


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

    def forward(self, x):
        for layer in self.layers.values():
            W = layer.weight          # [N, K]
            B = layer.bias            # [N]
            M = x.shape[0]
            K = x.shape[1]
            N = W.shape[0]
            x = x.contiguous()
            y = torch.empty((M, N), dtype=x.dtype, device=x.device)

            BM = triton.next_power_of_2(M)
            BN = triton.next_power_of_2(N)
            BK = triton.next_power_of_2(K)
            grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
            _fused_gemm_ln_kernel[grid](
                x, W, B, y, M, N, K, 1e-5,
                BM=BM, BN=BN, BK=BK,
            )
            x = y
        return x


num_layers = 3
input_dim = 128
hidden_dim = 64


def get_inputs():
    return [torch.randn(64, input_dim)]


def get_init_inputs():
    return [num_layers, input_dim, hidden_dim]
