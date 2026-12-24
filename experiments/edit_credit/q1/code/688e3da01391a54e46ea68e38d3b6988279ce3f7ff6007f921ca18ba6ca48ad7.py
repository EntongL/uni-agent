import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_ln_kernel(
    A_ptr, W_ptr, B_ptr, Y_ptr,
    M, N, K, eps,
    BM: tl.constexpr, BN: tl.constexpr, Kc: tl.constexpr,
):
    # Fused: C[m,n] = sum_k A[m,k]*W[n,k] + B[n]; Y = layer_norm(C, N)
    # Elementwise/reduction GEMM (no tl.dot) for tiny shapes.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    m_mask = rm < M
    n_mask = rn < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, Kc):
        a = tl.load(A_ptr + rm[:, None] * K + k, mask=m_mask[:, None], other=0.0).to(tl.float32)
        w = tl.load(W_ptr + rn[None, :] * K + k, mask=n_mask[None, :], other=0.0).to(tl.float32)
        acc += tl.sum(a[:, None, :] * w[None, :, :], axis=2)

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
        x = x.contiguous()
        for i in range(self.num_layers):
            layer = self.layers[f"layer{i}"]
            W = layer.weight          # [N, K]
            B = layer.bias            # [N]
            M = x.shape[0]
            K = x.shape[1]
            N = W.shape[0]
            y = torch.empty((M, N), dtype=x.dtype, device=x.device)

            BM = 32
            BN = 32
            grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
            _gemm_ln_kernel[grid](
                x, W, B, y, M, N, K, 1e-5,
                BM=BM, BN=BN, Kc=K,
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
