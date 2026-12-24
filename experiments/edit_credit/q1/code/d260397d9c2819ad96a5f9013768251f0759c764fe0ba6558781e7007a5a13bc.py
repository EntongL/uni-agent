import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# ------------------------- fused Linear + maximum(.,0) + Softplus -------------------------
#
# Reference operator:
#   x = F.linear(x, W, b)        # out = x @ W^T + b
#   x = torch.maximum(x, zeros)  # relu-like
#   x = F.softplus(x)            # log1p(exp(x))
#
# We run one Triton GEMM (out = x @ W^T + b) and, in the same kernel after the
# K-loop, apply the pointwise chain relu(softplus) on the accumulated tile.
# This keeps all operator math in Triton while the learned Linear weights/bias
# stay as genuine nn.Linear parameters (initialised to match PyTorch's init so
# the candidate reproduces the reference numerically).


@triton.jit
def _fused_linear_relu_softplus(
    X, W, B, Y,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    rm_c = tl.max_contiguous(tl.multiple_of(rm % M, BM), BM)
    rn_c = tl.max_contiguous(tl.multiple_of(rn % N, BN), BN)
    rk_c = tl.max_contiguous(tl.multiple_of(rk % K, BK), BK)

    Xp = X + rm_c[:, None] * K + rk_c[None, :]   # X[m, k]
    Wp = W + rn_c[:, None] * K + rk_c[None, :]   # W[n, k]; use W[n,k] as the dot B tile

    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for _k in range(0, tl.cdiv(K, BK)):
        a = tl.load(Xp)                       # (BM, BK)
        b = tl.load(Wp)                       # (BN, BK)
        acc = tl.dot(a, tl.trans(b), acc)
        Xp += BK
        Wp += BK

    bias = tl.load(B + rn_c)                  # (BN,)
    acc += bias[None, :]

    # pointwise chain: relu then softplus
    acc = tl.maximum(acc, tl.zeros((BM, BN), dtype=acc.dtype))
    acc = tl.log(1.0 + tl.exp(acc))

    Yp = Y + rm_c[:, None] * N + rn_c[None, :]
    mask_m = (rm < M)[:, None]
    mask_n = (rn < N)[None, :]
    tl.store(Yp, acc, mask=mask_m & mask_n)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = 512

        # genuine learned parameters, init matching PyTorch nn.Linear exactly
        # (kaiming_uniform a=sqrt(5), uniform(-1/sqrt(fan_in), 1/sqrt(fan_in)))
        fan_in = in_features
        bound = 1.0 / math.sqrt(fan_in)
        self.weight = nn.Parameter(
            torch.empty((self.out_features, in_features), dtype=torch.float32)
        )
        self.bias = nn.Parameter(torch.empty((self.out_features,), dtype=torch.float32))
        self._init_weights(bound)

    def _init_weights(self, bound):
        g = torch.Generator(device="cpu")
        self.weight.data = torch.empty(
            (self.out_features, self.in_features), dtype=torch.float32
        ).uniform_(-bound, bound)
        self.bias.data = torch.empty(
            (self.out_features,), dtype=torch.float32
        ).uniform_(-bound, bound)

    def forward(self, x):
        dev = x.device
        xf = x.contiguous().float()
        Wf = self.weight.to(dev).float().contiguous()
        bf = self.bias.to(dev).float().contiguous()

        M, K = xf.shape
        N = self.out_features

        y = torch.empty((M, N), dtype=torch.float32, device=dev)

        BM = 16 if M <= 16 else 32
        BN = 32
        BK = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _fused_linear_relu_softplus[grid](
            xf, Wf, bf, y,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return y


if __name__ == "__main__":
    import numpy as np

    in_features = 128

    def get_inputs():
        return [torch.randn(64, in_features)]

    class RefModel(nn.Module):
        def __init__(self, in_features):
            super().__init__()
            self.linear1 = nn.Linear(in_features, 512)
            self.softplus = nn.Softplus()

        def forward(self, x):
            x = self.linear1(x)
            x = torch.maximum(x, torch.zeros_like(x))
            x = self.softplus(x)
            return x

    def get_params(m):
        return {k: v.cpu().numpy() for k, v in m.named_parameters()}

    ref = RefModel(in_features)
    cand = ModelNew(in_features)

    ref_params = get_params(ref)
    cand_params = get_params(cand)

    for k, v in ref_params.items():
        ck = k.replace("linear1", "w").replace("weight", "weight").replace("bias", "bias")
        ck = ("weight" if "weight" in k else "bias")
        cand_params[ck][:] = v

    for _ in range(3):
        inputs = get_inputs()
        ref_out = ref(*inputs).cpu().numpy()
        cand_out = cand(*inputs).cpu().numpy()
        max_diff = np.max(np.abs(ref_out - cand_out))
        rel_err = max_diff / (np.max(np.abs(ref_out)) + 1e-9)
        print("max_diff:", max_diff, "rel_err:", rel_err)
        assert rel_err < 1e-4, "candidate diverges from reference"

    print("local numerical check PASSED")
