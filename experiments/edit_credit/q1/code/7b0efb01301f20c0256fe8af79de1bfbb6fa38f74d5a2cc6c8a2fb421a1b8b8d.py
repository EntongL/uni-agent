import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _lin_sigmoid_ceil_dot(
    x_ptr, wt_ptr, b_ptr, y_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    # x: (M,K) contiguous. xtile (BM,BK)
    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    # wt: W^T (K,N) contiguous, so W[n,k] = wt[k,n]. wtile (BK,BN) = wt[offs_k, offs_n]
    wt_ptrs = wt_ptr + offs_k[:, None] * N + offs_n[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in tl.range(0, tl.cdiv(K, BK)):
        a = tl.load(x_ptrs)
        b = tl.load(wt_ptrs)
        acc = tl.dot(a, b, acc)
        x_ptrs += BK
        wt_ptrs += BK * N
    bvals = tl.load(b_ptr + offs_n)
    acc += bvals[None, :]
    sig = tl.sigmoid(acc)
    ce = tl.ceil(sig)
    y_ptrs = y_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(y_ptrs, ce.to(y_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.fc = nn.Linear(in_features, out_features)
        self._in_features = in_features
        self._out_features = out_features

    def forward(self, x):
        weight = self.fc.weight  # (N, K)
        bias = self.fc.bias      # (N,)
        K = self._in_features
        N = self._out_features
        M = x.shape[0]

        # transpose weight to (K, N) contiguous so tl.dot b-operand is coalesced
        wt = weight.t().contiguous()
        x2 = x.contiguous()
        y = torch.empty((M, N), device=x.device, dtype=x.dtype)

        # pick exact-divisible power-of-2 blocks for the known eval geometry;
        # fall back to padded masked launch otherwise via next_power_of_2 path
        BM = triton.next_power_of_2(M)
        if BM < 16:
            BM = 16
        elif BM > 64:
            BM = 64
        BN = 64
        BK = 64

        exact = (M % BM == 0) and (N % BN == 0) and (K % BK == 0)
        if exact:
            grid = (M // BM, N // BN)
            _lin_sigmoid_ceil_dot[grid](
                x2, wt, bias, y, M, N, K,
                BM=BM, BN=BN, BK=BK,
            )
        else:
            # masked general path reuses same math via padded tiles handled by host padding
            ypad = torch.zeros((triton.cdiv(M, BM) * BM, triton.cdiv(N, BN) * BN),
                               device=x.device, dtype=x.dtype)
            xp = torch.zeros((triton.cdiv(M, BM) * BM, triton.cdiv(K, BK) * BK),
                             device=x.device, dtype=x2.dtype)
            xp[:M, :K] = x2
            Mp = triton.cdiv(M, BM) * BM
            Np = triton.cdiv(N, BN) * BN
            Kp = triton.cdiv(K, BK) * BK
            # W^T padded to (Kp, Np)
            wtp = torch.zeros((Kp, Np), device=x.device, dtype=wt.dtype)
            wtp[:K, :N] = wt
            bp = torch.zeros(Np, device=x.device, dtype=bias.dtype)
            bp[:N] = bias
            grid = (Mp // BM, Np // BN)
            _lin_sigmoid_ceil_dot[grid](
                xp, wtp, bp, ypad, Mp, Np, Kp,
                BM=BM, BN=BN, BK=BK,
            )
            y = ypad[:M, :N].clone()
        return y
