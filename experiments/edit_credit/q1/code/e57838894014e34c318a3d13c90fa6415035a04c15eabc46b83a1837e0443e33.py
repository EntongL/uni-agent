import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_layernorm_kernel(
    X, W, B, Y,
    eps, M, IN, H,
    BM: tl.constexpr, BN: tl.constexpr, K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    mm = rm < M
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in tl.range(0, K):
        a = tl.load(X + rm[:, None] * IN + k, mask=mm[:, None], other=0.0).to(tl.float32)
        b = tl.load(W + rn[None, :] * IN + k)
        acc += a * b
    bias = tl.load(B + rn)
    acc += bias[None, :]
    mean = tl.sum(acc, axis=1) / H
    xc = acc - mean[:, None]
    var = tl.sum(xc * xc, axis=1) / H
    y = xc / tl.sqrt(var + eps)[:, None]
    tl.store(Y + rm[:, None] * H + rn[None, :], y.to(Y.dtype.element_ty), mask=mm[:, None])


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim) for i in range(num_layers)}
        )

    def forward(self, x):
        x = x.contiguous()
        M, IN0 = x.shape
        H1 = self.layers["layer1"].out_features
        H2 = self.layers["layer2"].out_features
        y1 = torch.empty((M, H1), device=x.device, dtype=x.dtype)
        y2 = torch.empty((M, H2), device=x.device, dtype=x.dtype)
        l0 = self.layers["layer0"]
        l1 = self.layers["layer1"]
        l2 = self.layers["layer2"]
        BM = min(32, triton.next_power_of_2(M))
        _linear_layernorm_kernel[(triton.cdiv(M, BM), triton.cdiv(H1, 32))](
            x, l0.weight, l0.bias, y1, 1e-5, M, IN0, H1,
            BM=BM, BN=32, K=IN0,
        )
        _linear_layernorm_kernel[(triton.cdiv(M, BM), triton.cdiv(H2, 32))](
            y1, l1.weight, l1.bias, y2, 1e-5, M, H1, H2,
            BM=BM, BN=32, K=H1,
        )
        _linear_layernorm_kernel[(triton.cdiv(M, BM), triton.cdiv(H2, 32))](
            y2, l2.weight, l2.bias, y2, 1e-5, M, H2, H2,
            BM=BM, BN=32, K=H2,
        )
        return y2
