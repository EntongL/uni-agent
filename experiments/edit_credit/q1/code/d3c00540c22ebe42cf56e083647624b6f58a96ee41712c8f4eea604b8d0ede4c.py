import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _softplus_stable(a):
    # log(1 + exp(a)) numerically stable
    amax = tl.maximum(a, 0.0)
    return amax + tl.log(1.0 + tl.exp(-tl.abs(a)))


@triton.jit
def _linear_softplus_bias_kernel(
    Xp, Wp, LBp, OUTp,
    S,
    M, N, K, KP,
    BM: tl.constexpr, BN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, KP)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_k = offs_k < K
    mk2 = mask_m[:, None] & mask_k[None, :]
    nk2 = mask_n[:, None] & mask_k[None, :]

    # X: (M, K) row-major, stride K (use KP? no, real stride is K). X stored with K cols.
    x_ptrs = Xp + offs_m[:, None] * K + offs_k[None, :]
    # W: (N, K) row-major
    w_ptrs = Wp + offs_n[:, None] * K + offs_k[None, :]

    a = tl.load(x_ptrs, mask=mk2, other=0.0)   # (BM, KP)
    b = tl.load(w_ptrs, mask=nk2, other=0.0)   # (BN, KP)

    # out[m,n] = sum_k a[m,k] * b[n,k]
    prod = a[:, None, :] * b[None, :, :]       # (BM, BN, KP)
    acc = tl.sum(prod, 2)                      # (BM, BN)

    lb = tl.load(LBp + offs_n, mask=mask_n, other=0.0)  # (BN,)
    val = acc + lb[None, :] + S
    sp = _softplus_stable(val)

    out_ptrs = OUTp + offs_m[:, None] * N + offs_n[None, :]
    omask = mask_m[:, None] & mask_n[None, :]
    tl.store(out_ptrs, sp, mask=omask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_list, num_parameters):
        super(ModelNew, self).__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.bias_list = nn.ParameterList([nn.Parameter(torch.randn(1)) for _ in range(num_parameters)])
        self.bias_list.extend(bias_list)
        self._in_features = in_features
        self._out_features = out_features

    def forward(self, x):
        K = self._in_features
        N = self._out_features
        M = x.shape[0]
        x2 = x.reshape(M, K).contiguous()

        S = 0.0
        for b in self.bias_list:
            S = S + b.detach().reshape(())
        Sval = float(S.item())

        W = self.linear.weight.contiguous()   # (N, K)
        lb = self.linear.bias
        if lb is None:
            lb = torch.zeros(N, device=x.device, dtype=x.dtype)
        lb = lb.contiguous()

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = max(min(triton.next_power_of_2(M), 32), 1)
        BN = max(min(triton.next_power_of_2(N), 32), 1)
        KP = max(triton.next_power_of_2(K), 1)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_softplus_bias_kernel[grid](
            x2, W, lb, out,
            Sval,
            M, N, K, KP,
            BM=BM, BN=BN,
        )
        return out


def get_inputs():
    return [torch.randn(16, 4)]


def get_init_inputs():
    import torch.nn as _nn
    return [4, 2, [_nn.Parameter(torch.randn(1)) for _ in range(4)], 3]
