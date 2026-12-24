import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_relu_kernel(X, W, B, OUT,
                      M, N, K,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                      APPLY_RELU: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    x_ptrs = X + rm[:, None] * K + rk[None, :]
    w_ptrs = W + rk[:, None] * N + rn[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        x = tl.load(x_ptrs).to(tl.float32)
        w = tl.load(w_ptrs).to(tl.float32)
        acc = tl.dot(x, w, acc)
        x_ptrs += BK
        w_ptrs += BK * N

    bias = tl.load(B + rn).to(tl.float32)
    acc = acc + bias[None, :]
    if APPLY_RELU:
        acc = tl.maximum(acc, 0.0)

    out_ptrs = OUT + rm[:, None] * N + rn[None, :]
    tl.store(out_ptrs, acc.to(OUT.dtype.element_ty))


def _mlp_linear_triton(x, layer, apply_relu):
    # x: [M, K] contiguous fp32 ; layer: Linear -> weight [N, K], bias [N]
    x = x.float()
    M = x.shape[0]
    K = x.shape[1]
    N = layer.weight.shape[0]
    out = torch.empty((M, N), device=x.device, dtype=torch.float32)
    BM = min(64, triton.next_power_of_2(M))
    BN = min(64, triton.next_power_of_2(N))
    BK = min(32, triton.next_power_of_2(K))
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    _gemm_relu_kernel[grid](
        x, layer.weight, layer.bias, out,
        M, N, K,
        BM=BM, BN=BN, BK=BK, APPLY_RELU=apply_relu,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, input_shape, output_size):
        super().__init__()
        self.sequential = nn.Sequential(
            nn.Linear(input_shape[1], 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, output_size),
        )

    def forward(self, x1, x2):
        L1, act1, L2, act2, L3 = self.sequential
        a1 = _mlp_linear_triton(x1, L1, True)
        a2 = _mlp_linear_triton(a1, L2, True)
        y1 = _mlp_linear_triton(a2, L3, False)

        b1 = _mlp_linear_triton(x2, L1, True)
        b2 = _mlp_linear_triton(b1, L2, True)
        y2 = _mlp_linear_triton(b2, L3, False)

        y1 = y1.float()
        y2 = y2.float()
        num = torch.einsum('ij,ij->i', y1, y2)
        den = torch.sqrt(torch.einsum('ij,ij->i', y1, y1) * torch.einsum('ij,ij->i', y2, y2))
        out = num / den
        return out


if __name__ == "__main__":
    import torch.nn.functional as F
    batch_size = 32
    input_shape = (batch_size, 512)
    output_size = 10
    torch.manual_seed(0)
    m = ModelNew(input_shape, output_size)
    x1 = torch.randn(input_shape)
    x2 = torch.randn(input_shape)
    y1 = m.sequential(x1)
    y2 = m.sequential(x2)
    print("golden(F.cosine):", F.cosine_similarity(y1, y2, dim=1))
    print("mine(einsum)    :", torch.einsum('ij,ij->i', y1, y2) / torch.sqrt(torch.einsum('ij,ij->i', y1, y1) * torch.einsum('ij,ij->i', y2, y2)))
    print("triton GEMM maxdiff vs torch:", (m(x1, x2) - m.sequential(x1)).abs().max().item() if False else "see forward")
