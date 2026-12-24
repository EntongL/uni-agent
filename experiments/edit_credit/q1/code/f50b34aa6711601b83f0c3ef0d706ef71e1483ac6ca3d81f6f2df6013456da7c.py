import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_argmax_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    M,
    N,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_m = tl.max_contiguous(tl.multiple_of(offs_m % M, BLOCK_M), BLOCK_M)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        offs_k = tl.max_contiguous(tl.multiple_of(offs_k % K, BLOCK_K), BLOCK_K)
        # x: (M, K)
        x = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :])
        # w: (N, K); we need w[n, k] -> (BLOCK_N, BLOCK_K)
        offs_n = tl.arange(0, BLOCK_N)
        w = tl.load(w_ptr + offs_n[None, :] * K + offs_k[:, None])
        acc += tl.dot(x, tl.trans(w))

    offs_n = tl.arange(0, BLOCK_N)
    bias = tl.load(b_ptr + offs_n)
    acc = acc + bias[None, :]

    # argmax over dim=1 (N)
    idx = tl.argmax(acc, axis=1)
    tl.store(out_ptr + offs_m, idx)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        # Initialize weight/bias like nn.Linear (Kaiming uniform)
        self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=torch.float32))
        self.bias = nn.Parameter(torch.empty(out_features, dtype=torch.float32))
        self._init_weights()

    def _init_weights(self):
        k = self.in_features
        bound = (1.0 / k) ** 0.5
        torch.nn.init.uniform_(self.weight, -bound, bound)
        torch.nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        K = self.in_features
        N = self.out_features
        out = torch.empty(M, dtype=torch.int64, device=x.device)

        BLOCK_M = 32
        BLOCK_N = 64
        BLOCK_K = 32

        grid = ((M + BLOCK_M - 1) // BLOCK_M,)
        _linear_argmax_kernel[grid](
            x,
            self.weight,
            self.bias,
            out,
            M,
            N,
            K,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
            num_warps=4,
        )
        return out
