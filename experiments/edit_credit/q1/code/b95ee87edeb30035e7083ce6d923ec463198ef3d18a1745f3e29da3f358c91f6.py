import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _onehot_gemm_relu(x_ptr, W_ptr, b_ptr, out_ptr,
                      N, C, D,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    rm = pid * BM + tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rk = tl.arange(0, BK)
    mm = rm < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, C, BK):
        kk = k0 + rk
        oh = (kk[None, :] == tl.load(x_ptr + rm)[:, None]).to(tl.float32)
        w = tl.load(W_ptr + kk[:, None] * D + rn[None, :], mask=(kk[:, None] < C), other=0.0)
        acc += tl.dot(oh, w)
    bias = tl.load(b_ptr + rn)
    acc += bias[None, :]
    acc = tl.maximum(acc, 0.0)
    tl.store(out_ptr + rm[:, None] * D + rn[None, :], acc, mask=mm[:, None])


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.classes = int(classes)
        self.embedding_dim = int(embedding_dim)
        self.seq = nn.Sequential(nn.Linear(classes, embedding_dim), nn.ReLU())

    def forward(self, x):
        C = self.classes
        D = self.embedding_dim
        x = x.reshape(-1)
        N = x.numel()
        dev = x.device
        x64 = x.to(torch.int64)
        W = self.seq[0].weight            # [D, C]
        b = self.seq[0].bias              # [D]
        out = torch.empty((N, D), dtype=torch.float32, device=dev)
        BM, BN, BK = 32, 128, 8
        grid = (triton.cdiv(N, BM),)
        _onehot_gemm_relu[grid](x64, W, b, out, N, C, D, BM=BM, BN=BN, BK=BK)
        return out
