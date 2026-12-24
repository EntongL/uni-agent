import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_layers_kernel(
    X0,
    W0, B0, W1, B1, W2, B2,
    Y,
    eps,
    M,
    IN0, H1, H2,
    BM: tl.constexpr, BN: tl.constexpr,
    K0: tl.constexpr, KH1: tl.constexpr, KH2: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    mm = rm < M

    # ---- layer 0: Linear(IN0 -> H1) + LayerNorm ----
    acc0 = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in tl.range(0, K0):
        a = tl.load(X0 + rm[:, None] * IN0 + k0, mask=mm[:, None], other=0.0)
        b = tl.load(W0 + rn[None, :] * IN0 + k0)
        acc0 += a * b
    bias0 = tl.load(B0 + rn)
    acc0 += bias0[None, :]
    mean0 = tl.sum(acc0, axis=1) / H1
    xc0 = acc0 - mean0[:, None]
    var0 = tl.sum(xc0 * xc0, axis=1) / H1
    x0 = xc0 / tl.sqrt(var0 + eps)[:, None]

    # ---- layer 1: Linear(H1 -> H2) + LayerNorm ----
    acc1 = tl.zeros((BM, BN), dtype=tl.float32)
    for k1 in tl.range(0, KH1):
        a = tl.load(Y + rm[:, None] * H1 + k1, mask=mm[:, None], other=0.0).to(tl.float32)
        b = tl.load(W1 + rn[None, :] * H1 + k1)
        acc1 += a * b
    bias1 = tl.load(B1 + rn)
    acc1 += bias1[None, :]
    mean1 = tl.sum(acc1, axis=1) / H2
    xc1 = acc1 - mean1[:, None]
    var1 = tl.sum(xc1 * xc1, axis=1) / H2
    x1 = xc1 / tl.sqrt(var1 + eps)[:, None]

    # ---- layer 2: Linear(H2 -> H2) + LayerNorm (store) ----
    acc2 = tl.zeros((BM, BN), dtype=tl.float32)
    for k2 in tl.range(0, KH2):
        a = tl.load(Y + rm[:, None] * H2 + k2, mask=mm[:, None], other=0.0).to(tl.float32)
        b = tl.load(W2 + rn[None, :] * H2 + k2)
        acc2 += a * b
    bias2 = tl.load(B2 + rn)
    acc2 += bias2[None, :]
    mean2 = tl.sum(acc2, axis=1) / H2
    xc2 = acc2 - mean2[:, None]
    var2 = tl.sum(xc2 * xc2, axis=1) / H2
    x2 = xc2 / tl.sqrt(var2 + eps)[:, None]
    tl.store(Y + rm[:, None] * H2 + rn[None, :], x2.to(Y.dtype.element_ty), mask=mm[:, None])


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
        Y = torch.empty((M, H2), device=x.device, dtype=x.dtype)
        l0 = self.layers["layer0"]
        l1 = self.layers["layer1"]
        l2 = self.layers["layer2"]
        BM = min(64, triton.next_power_of_2(M))
        BN = min(64, triton.next_power_of_2(H2))
        _fused_layers_kernel[(triton.cdiv(M, BM), triton.cdiv(H2, BN))](
            x,
            l0.weight, l0.bias, l1.weight, l1.bias, l2.weight, l2.bias,
            Y,
            1e-5, M, IN0, H1, H2,
            BM=BM, BN=BN,
            K0=IN0, KH1=H1, KH2=H2,
        )
        return Y
