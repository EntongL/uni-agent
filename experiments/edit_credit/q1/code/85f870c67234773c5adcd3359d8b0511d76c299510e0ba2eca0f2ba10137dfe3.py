import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_elu_hardshrink_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    stride_om, stride_on,
    stride_xm, stride_xk,
    stride_wk, stride_wn,
    NUM_TILES,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    num_tiles = NUM_TILES

    for tile_id in tl.range(pid, num_tiles, tl.num_programs(0)):
        pid_m = tile_id % num_pid_m
        pid_n = tile_id // num_pid_m

        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_n = pid_n * BN + tl.arange(0, BN)
        offs_k = tl.arange(0, BK)

        x_ptrs = x_ptr + (offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk)
        w_ptrs = w_ptr + (offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn)

        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for _ in range(0, tl.cdiv(K, BK)):
            a = tl.load(x_ptrs)
            b = tl.load(w_ptrs)
            acc = tl.dot(a, b, acc)
            x_ptrs += BK * stride_xk
            w_ptrs += BK * stride_wk

        # F.linear: out = x @ W^T + b ; W is (out_features, in_features) row-major.
        bvec = tl.load(b_ptr + offs_n)
        acc = acc + bvec[None, :]

        # ELU(x) = x if x > 0 else expm1(x)
        acc = tl.where(acc > 0, acc, tl.exp(acc) - 1.0)

        # Hardshrink(x) = x if |x| > 0.5 else 0
        acc = tl.where(tl.abs(acc) > 0.5, acc, 0.0)

        out_ptrs = out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
        tl.store(out_ptrs, acc)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.w = torch.randn(out_features, in_features)
        self.b = torch.zeros(out_features)

    def forward(self, x):
        x2 = x.contiguous()
        M, K = x2.shape
        N = self.out_features
        w = self.w.to(x2.device)
        b = self.b.to(x2.device)
        out = torch.empty((M, N), dtype=torch.float32, device=x2.device)

        BM = min(128, triton.next_power_of_2(M))
        BN = 128
        BK = 64
        num_pid_m = triton.cdiv(M, BM)
        num_pid_n = triton.cdiv(N, BN)
        num_tiles = num_pid_m * num_pid_n
        grid = (min(256, num_tiles),)
        _linear_elu_hardshrink_kernel[grid](
            x2, w, b, out,
            M, N, K,
            out.stride(0), out.stride(1),
            x2.stride(0), x2.stride(1),
            w.stride(0), w.stride(1),
            num_tiles,
            BM=BM, BN=BN, BK=BK,
        )
        return out


def get_inputs():
    return [torch.randn(16, 2048)]


def get_init_inputs():
    return [2048, 1024]
