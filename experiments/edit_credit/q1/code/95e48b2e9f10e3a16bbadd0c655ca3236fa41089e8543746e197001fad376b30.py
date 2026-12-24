import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.maximum(tl.minimum(x, 1.0), 0.0)
    tl.store(y_ptr + offs, x, mask=mask)


@triton.jit
def _mm_bcast_clamp_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs)
        b = tl.load(w_ptrs)
        acc = tl.dot(a, tl.trans(b), acc)
        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(b_ptr + offs_n)
    acc = acc + bias[None, :]
    acc = tl.maximum(tl.minimum(acc, 1.0), 0.0)
    acc = acc.to(out_ptr.dtype.element_ty)

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        w = torch.empty((out_features, in_features), dtype=torch.float32)
        nn.init.kaiming_uniform_(w, a=5 ** 0.5)
        b = torch.empty((out_features,), dtype=torch.float32)
        bound = (1.0 / max(1, in_features)) ** 0.5
        nn.init.uniform_(b, -bound, bound)
        self.register_buffer("weight", w)
        self.register_buffer("bias", b)

    def forward(self, x):
        x2 = x.reshape(-1, self.in_features)
        M, K = x2.shape
        N = self.out_features

        xc = torch.empty_like(x2)
        numel = x2.numel()
        BLOCK = 1024
        _clamp_kernel[(triton.cdiv(numel, BLOCK),)](x2, xc, numel, BLOCK_SIZE=BLOCK)

        out = torch.empty((M, N), dtype=x2.dtype, device=x2.device)
        BM = min(triton.next_power_of_2(M), 64)
        BN = min(triton.next_power_of_2(N), 64)
        BK = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _mm_bcast_clamp_kernel[grid](xc, self.weight, self.bias, out, M, N, K,
                                     BM=BM, BN=BN, BK=BK)
        return out


if __name__ == "__main__":
    m = ModelNew(1024, 512)
    xi = torch.randn(128, 1024)
    o = m(xi)
    print(o.shape)
