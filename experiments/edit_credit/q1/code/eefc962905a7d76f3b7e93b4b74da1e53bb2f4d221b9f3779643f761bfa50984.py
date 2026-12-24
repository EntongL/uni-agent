import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _one_hot_gemm_relu_kernel(X, W, BIAS, O, N, C: tl.constexpr, NCT: tl.constexpr,
                              NT: tl.constexpr):
    pid = tl.program_id(0)
    n0 = pid * NCT
    x = tl.load(X + pid)
    offs = tl.arange(0, NT)
    mask = offs < N
    # W shape [N, C]; weight row x is the one-hot GEMV result for this batch.
    acc = tl.load(W + x * C + n0 + offs, mask=mask, other=0.0)
    bias = tl.load(BIAS + n0 + offs, mask=mask, other=0.0)
    acc = acc + bias
    acc = tl.maximum(acc, 0.0)
    tl.store(O + pid * N + n0 + offs, acc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.classes = classes
        self.embedding_dim = embedding_dim
        self.lin = nn.Linear(classes, embedding_dim)
        self.act = nn.ReLU()

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        C = self.classes
        N = self.embedding_dim
        out = torch.empty((B, N), device=x.device, dtype=torch.float32)
        NT = 64
        NCT = triton.cdiv(N, NT)
        _one_hot_gemm_relu_kernel[(B,)](x, self.lin.weight, self.lin.bias, out, N,
                                        C=C, NCT=NCT, NT=NT)
        return out


def get_inputs():
    batch_size = 32
    classes = 10
    return [torch.randint(0, classes, (batch_size,))]


def get_init_inputs():
    return [10, 512]
