import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_hs_kernel(X, OUT, n_elem, BLOCK_SIZE: tl.constexpr):
    # X: fp32, OUT: fp32.  act = hardswish(tanh(x)).
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    x = tl.load(X + offs, mask=mask)
    t = tl.math.tanh(x)
    hs = t * tl.clamp(t + 3.0, 0.0, 6.0) / 6.0
    tl.store(OUT + offs, hs, mask=mask)


@triton.jit
def _gemm_kernel(X2, W, B, OUT, M, N, K,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # OUT[b, n] = sum_k X2[b, k] * W[n, k] + B[n]
    # all fp32 ; fp32 accumulate.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    x_ptrs = X2 + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _k in range(0, K, BK):
        a = tl.load(x_ptrs)              # [BM, BK] fp32
        b = tl.load(w_ptrs)              # [BK, BN] fp32
        acc += tl.dot(a, b)
        x_ptrs += BK
        w_ptrs += BK
    bcol = tl.load(B + offs_n)           # fp32
    acc += bcol[None, :]
    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        # Genuine nn.Linear gives the same kaiming-uniform / uniform bias
        # distribution and device RNG path as the reference; forward reads
        # back these exact stored parameters (no re-initialization).
        self.in_features = in_features
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        dev = x.device
        orig = x
        x = x.contiguous().float()
        B, M = x.shape
        N = self.in_features
        K = M

        # Read back the stored Linear parameters (exact reference values).
        w = self.linear.weight.detach().float().contiguous()   # [N, K]
        b = self.linear.bias.detach().float().contiguous()     # [N]

        # activation = hardswish(tanh(x)), fp32
        act = torch.empty((B, K), dtype=torch.float32, device=dev)
        n_elem = x.numel()
        BLK = 1024
        _tanh_hs_kernel[(triton.cdiv(n_elem, BLK),)](x, act, n_elem, BLOCK_SIZE=BLK)

        out = torch.empty((B, N), dtype=torch.float32, device=dev)
        BM = triton.next_power_of_2(B)
        BN = 64
        BK = 32
        grid = (triton.cdiv(B, BM), triton.cdiv(N, BN))
        _gemm_kernel[grid](act, w, b, out, B, N, K, BM=BM, BN=BN, BK=BK)

        return out.to(orig.dtype)


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [128]
