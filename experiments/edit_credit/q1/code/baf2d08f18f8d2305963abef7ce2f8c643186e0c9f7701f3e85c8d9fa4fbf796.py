import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_mm1(X, WT, bias, out, K, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * 32 + tl.arange(0, 32)
    rn = tl.arange(0, 32)
    acc = tl.zeros((32, 32), dtype=tl.float32)
    for kk in range(0, K, BK):
        rk = kk + tl.arange(0, BK)
        a = tl.load(X + rm[:, None] * K + rk[None, :])
        b = tl.load(WT + rn[None, :] * K + rk[:, None])
        acc += tl.dot(a, b)
    acc = tl.maximum(acc + tl.load(bias + rn)[None, :], 0.0)
    tl.store(out + rm[:, None] * 32 + rn[None, :], acc)


@triton.jit
def _relu_mm2(X, WT, bias, out):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * 32 + tl.arange(0, 32)
    rn = tl.arange(0, 32)
    rk = tl.arange(0, 256)
    a = tl.load(X + rm[:, None] * 256 + rk[None, :])
    b = tl.load(WT + rn[None, :] * 256 + rk[:, None])
    acc = tl.dot(a, b)
    acc = tl.maximum(acc + tl.load(bias + rn)[None, :], 0.0)
    tl.store(out + rm[:, None] * 32 + rn[None, :], acc)


@triton.jit
def _cosine3(R1, R2, WT, bias, out):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * 32 + tl.arange(0, 32)
    rn = tl.arange(0, 32)
    rk = tl.arange(0, 128)
    b = tl.load(WT + rn[None, :] * 128 + rk[:, None])
    a1 = tl.load(R1 + rm[:, None] * 128 + rk[None, :])
    a2 = tl.load(R2 + rm[:, None] * 128 + rk[None, :])
    bv = tl.load(bias + rn)[None, :]
    c1 = tl.dot(a1, b) + bv
    c2 = tl.dot(a2, b) + bv
    cos = tl.sqrt(tl.maximum(tl.sum(c1 * c1, 1) * tl.sum(c2 * c2, 1), 1e-24))
    c12 = c1 * c2
    tl.store(out + pid_m * 32 + pid_n,
             tl.sum(c12 * tl.where(rn[None, :] == pid_n, 1.0 / cos[:, None], 0.0), 1))


class ModelNew(nn.Module):
    def __init__(self, input_shape, output_size):
        super().__init__()
        self.input_shape = tuple(input_shape)
        self.output_size = int(output_size)
        self.linear = nn.Sequential(
            nn.Linear(input_shape[1], 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, output_size),
        )

    def forward(self, x1, x2):
        dev = x1.device
        B, K = int(x1.shape[0]), int(x1.shape[1])
        W0t = self.linear[0].weight.contiguous().t().contiguous()  # [256,K]
        b0 = self.linear[0].bias.contiguous()
        W1t = self.linear[2].weight.contiguous().t().contiguous()  # [32,256]
        b1 = self.linear[2].bias.contiguous()
        W2t = self.linear[4].weight.contiguous().t().contiguous()  # [32,128]
        b2 = self.linear[4].bias.contiguous()

        h1a = torch.empty((B, 256), device=dev, dtype=torch.float32)
        h1b = torch.empty((B, 256), device=dev, dtype=torch.float32)
        h2a = torch.empty((B, 32), device=dev, dtype=torch.float32)
        h2b = torch.empty((B, 32), device=dev, dtype=torch.float32)
        out = torch.empty((B,), device=dev, dtype=torch.float32)

        g = (B // 32, 8)
        _relu_mm1[g](x1, W0t, b0, h1a, K, BK=64)
        _relu_mm1[g](x2, W0t, b0, h1b, K, BK=64)
        _relu_mm2[g](h1a, W1t, b1, h2a)
        _relu_mm2[g](h1b, W1t, b1, h2b)
        _cosine3[(B // 32, 32)](h2a, h2b, W2t, b2, out)
        return out
