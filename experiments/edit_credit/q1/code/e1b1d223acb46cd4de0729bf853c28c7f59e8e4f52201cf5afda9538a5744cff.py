import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_lor_kernel(Xp, Op, M, N,
                     BLOCK_I: tl.constexpr, BLOCK_J: tl.constexpr):
    # Xp: (M, N) float, row-major, stride (N, 1)
    # Op: (M, N) bool, row-major, stride (N, 1)
    # out[i, j] = (relu(X[i, j]) != 0) OR (relu(X[j, i]) != 0)
    # relu(t) != 0  <=>  t > 0
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)

    offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    offs_j = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)

    mask_i = offs_i < M
    mask_j = offs_j < N

    # block of X[i, j]
    x_ptrs = Xp + offs_i[:, None] * N + offs_j[None, :]
    xmask = mask_i[:, None] & mask_j[None, :]
    xv = tl.load(x_ptrs, mask=xmask, other=0.0)
    a = xv > 0.0  # relu(x[i,j]) != 0

    # block of X[j, i] : element (i,j) uses X[j, i]
    xt_ptrs = Xp + offs_j[:, None] * N + offs_i[None, :]
    xtmask = mask_j[:, None] & mask_i[None, :]
    xtv = tl.load(xt_ptrs, mask=xtmask, other=0.0)
    b = xtv > 0.0  # relu(x[j,i]) != 0  -> shape (BLOCK_J, BLOCK_I)

    res = a | tl.trans(b)  # (BLOCK_I, BLOCK_J)

    o_ptrs = Op + offs_i[:, None] * N + offs_j[None, :]
    tl.store(o_ptrs, res, mask=xmask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M, N), dtype=torch.bool, device=x.device)

        BLOCK_I = 32
        BLOCK_J = 32
        grid = (triton.cdiv(M, BLOCK_I), triton.cdiv(N, BLOCK_J))
        _relu_lor_kernel[grid](x, out, M, N,
                               BLOCK_I=BLOCK_I, BLOCK_J=BLOCK_J)
        return out


def get_inputs():
    batch_size, in_features = 128, 128
    return [torch.randn(batch_size, in_features)]


def get_init_inputs():
    return [128, 64]
