import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_kernel(
    x1_ptr, x2_ptr,
    w0_ptr, b0_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr,
    out_ptr,
    B, M, K, K2,
    BM: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = tl.arange(0, 32)

    def gemm_relu(A, Wt, bias, M_, K_, KBLK, RELU):
        acc = tl.zeros((BM, 32), dtype=tl.float32)
        for kk in range(0, K_, KBLK):
            rk = kk + tl.arange(0, KBLK)
            a = tl.load(A + rm[:, None] * K_ + rk[None, :])
            w = tl.load(Wt + rn[:, None] * K_ + rk[None, :])
            acc += tl.dot(a, tl.trans(w))
        biasv = tl.load(bias + rn)
        acc = acc + biasv[None, :]
        if RELU:
            acc = tl.maximum(acc, 0.0)
        return acc

    h1a = gemm_relu(x1_ptr, w0_ptr, b0_ptr, M, K, BK, True)
    h1b = gemm_relu(x2_ptr, w0_ptr, b0_ptr, M, K, BK, True)
    h2a = gemm_relu(h1a, w1_ptr, b1_ptr, M, K2, 32, True)
    h2b = gemm_relu(h1b, w1_ptr, b1_ptr, M, K2, 32, True)
    c1 = gemm_relu(h2a, w2_ptr, b2_ptr, M, 128, 128, False)
    c2 = gemm_relu(h2b, w2_ptr, b2_ptr, M, 128, 128, False)

    dot11 = tl.sum(c1 * c1, 1)
    dot22 = tl.sum(c2 * c2, 1)
    dot12 = tl.sum(c1 * c2, 1)
    den12 = tl.maximum(tl.sqrt(dot11 * dot22), 1e-12)
    val = dot12 / den12
    r1 = pid_m * BM + pid_n
    tl.store(out_ptr + r1, tl.sum(tl.where(rn[None, :] == pid_n, val[:, None], 0.0), 1))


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
        M = self.output_size
        K2 = 128
        w0 = self.linear[0].weight.contiguous()
        b0 = self.linear[0].bias.contiguous()
        w1 = self.linear[2].weight.contiguous()
        b1 = self.linear[2].bias.contiguous()
        w2 = self.linear[4].weight.contiguous()
        b2 = self.linear[4].bias.contiguous()
        out = torch.empty((B,), device=dev, dtype=torch.float32)
        BM = 32
        BK = 128
        _cosine_kernel[(B // BM, 32)](
            x1, x2, w0, b0, w1, b1, w2, b2, out,
            B, M, K, K2, BM=BM, BK=BK,
        )
        return out
