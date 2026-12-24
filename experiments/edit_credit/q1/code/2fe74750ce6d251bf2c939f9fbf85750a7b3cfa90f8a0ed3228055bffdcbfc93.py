import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _matmul_relu_clamp_kernel(
    A, B, Bias, Out,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_om, stride_on,
    HAS_BIAS, HAS_RELU, HAS_CLAMP,
    clamp_min, clamp_max,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    grid_m = tl.cdiv(M, BM)
    grid_n = tl.cdiv(N, BN)
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = tl.minimum(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // group_size

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = A + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = B + (offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn)

    acc = tl.zeros((BM, BN), dtype=A.dtype.element_ty)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b)
        a_ptrs += BK * stride_ak
        b_ptrs += BK * stride_bk

    if HAS_BIAS:
        bvals = tl.load(Bias + offs_n)
        acc += bvals[None, :]

    if HAS_RELU:
        acc = tl.maximum(acc, 0.0)
    if HAS_CLAMP:
        acc = tl.minimum(tl.maximum(acc, clamp_min), clamp_max)

    c_ptrs = Out + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, acc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, clamp_min, clamp_max, module_dict):
        super().__init__()
        self.module_dict = nn.ModuleDict(module_dict)
        self.in_features = in_features
        self.out_features = out_features
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

    def forward(self, x):
        x = x.contiguous()
        # Reference applies modules in insertion order: linear1 -> relu -> linear2,
        # then a final clamp.  So y = clamp( linear2( relu( linear1(x) ) ) ).
        # The two nn.Linear layers are matched by their (in,out) dims: linear1 maps
        # in_features -> out_features, linear2 maps out_features -> in_features.
        # (In the reference they are distinct, so this is unambiguous.)
        linear = [m for m in self.module_dict.values() if isinstance(m, nn.Linear)]
        l1 = [m for m in linear if m.in_features == self.in_features
              and m.out_features == self.out_features]
        l2 = [m for m in linear if m.in_features == self.out_features
              and m.out_features == self.in_features]
        if len(l1) != 1 or len(l2) != 1:
            # Fall back to deterministic module names.
            l1 = [self.module_dict["linear1"]]
            l2 = [self.module_dict["linear2"]]
        w1, b1 = l1[0].weight, l1[0].bias   # linear1: (in -> out)
        w2, b2 = l2[0].weight, l2[0].bias   # linear2: (out -> in)

        M = x.shape[0]
        K1 = self.in_features      # linear1 input dim
        N = self.out_features      # linear1 output dim == linear2 input dim
        K2 = self.in_features      # linear2 output dim

        BM = min(64, triton.next_power_of_2(M))
        BN = min(64, triton.next_power_of_2(N))
        BK = min(64, triton.next_power_of_2(K1))

        def grid(Mm, Nn):
            return (triton.cdiv(Mm, BM) * triton.cdiv(Nn, BN),)

        # h = relu(linear1(x))  (x: (M, in) @ w1: (in, out) -> (M, out))
        h = torch.empty((M, N), device=x.device, dtype=x.dtype)
        _matmul_relu_clamp_kernel[grid(M, N)](
            x, w1, b1, h,
            M, N, K1,
            x.stride(0), x.stride(1),
            w1.stride(0), w1.stride(1),
            h.stride(0), h.stride(1),
            True, True, False,
            self.clamp_min, self.clamp_max,
            BM=BM, BN=BN, BK=BK, GROUP_M=8,
        )

        # y = clamp(linear2(h))  (h: (M, out) @ w2: (out, in) -> (M, in))
        y = torch.empty((M, K2), device=x.device, dtype=x.dtype)
        _matmul_relu_clamp_kernel[grid(M, K2)](
            h, w2, b2, y,
            M, K2, N,
            h.stride(0), h.stride(1),
            w2.stride(0), w2.stride(1),
            y.stride(0), y.stride(1),
            True, False, True,
            self.clamp_min, self.clamp_max,
            BM=BM, BN=BN, BK=BK, GROUP_M=8,
        )
        return y
