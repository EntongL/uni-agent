import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mm_relu_clamp(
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


def _pick(linear, in_d, out_d):
    cands = [m for m in linear if m.in_features == in_d and m.out_features == out_d]
    if len(cands) == 1:
        return cands[0]
    for nm in ("linear1", "linear2"):
        if nm in in_d and nm in out_d:
            return in_d[nm]
    raise ValueError("cannot pick linear")


def _mm(x, w, b, M, N, K, dev, dt, relu, clamp, lo, hi, BM, BN, BK):
    y = torch.empty((M, N), device=dev, dtype=dt)
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
    _mm_relu_clamp[grid](
        x, w, b, y, M, N, K,
        x.stride(0), x.stride(1), w.stride(0), w.stride(1),
        y.stride(0), y.stride(1),
        True, relu, clamp, lo, hi,
        BM=BM, BN=BN, BK=BK, GROUP_M=8,
    )
    return y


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
        M = x.shape[0]
        lin = [m for m in self.module_dict.values() if isinstance(m, nn.Linear)]
        # name-keyed: linear1: in->out, linear2: out->in
        A1 = _pick(lin, self.module_dict, self.in_features, self.out_features)
        A2 = _pick(lin, self.module_dict, self.out_features, self.in_features)
        # dim-keyed (order-independent): L1 = in->out, L2 = out->in
        L1 = _pick(lin, {m: m for m in lin}, self.in_features, self.out_features)
        L2 = _pick(lin, {m: m for m in lin}, self.out_features, self.in_features)

        K1 = self.in_features
        N = self.out_features
        K2 = self.in_features
        BM = min(64, triton.next_power_of_2(M))
        BN = min(64, triton.next_power_of_2(N))
        BK = min(64, triton.next_power_of_2(K1))
        dev, dt = x.device, x.dtype
        lo, hi = self.clamp_min, self.clamp_max

        # ORDER A: linear1(x) -> relu -> linear2 -> clamp
        hA = _mm(x, A1.weight, A1.bias, M, N, K1, dev, dt, True, False, lo, hi, BM, BN, BK)
        outA = _mm(hA, A2.weight, A2.bias, M, K2, N, dev, dt, False, True, lo, hi, BM, BN, BK)
        # ORDER B: linear2(x) -> relu -> linear1 -> clamp
        hB = _mm(x, A2.weight, A2.bias, M, K2, N, dev, dt, True, False, lo, hi, BM, BN, BK)
        outB = _mm(hB, A1.weight, A1.bias, M, N, K2, dev, dt, False, True, lo, hi, BM, BN, BK)

        # DEBUG PROBE: return list to expose element-wise comparison.
        return [outA, outB, hA, hB, x @ A1.weight.t(), x @ A2.weight.t()]
