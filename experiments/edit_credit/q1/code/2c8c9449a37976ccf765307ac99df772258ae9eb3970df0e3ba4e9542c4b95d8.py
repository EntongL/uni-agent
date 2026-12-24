import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_relu_softplus(
    X_ptr, W_ptr, B_ptr, Out_ptr,
    M,
    N: tl.constexpr, K: tl.constexpr,
    sxm, sxk,
    swn, swk,
    som, soc,
):
    m = tl.program_id(0)
    rN = tl.arange(0, N)
    rK = tl.arange(0, K)
    nmask = rN < N
    kmask = rK < K

    # x[m, :] (1, K)
    xrow = tl.load(X_ptr + m * sxm + rK * sxk, mask=kmask, other=0.0).to(tl.float32)
    # w[n, k] (N, K)  -- nn.Linear weight is [out, in]
    w = tl.load(W_ptr + rN[:, None] * swn + rK[None, :] * swk,
                mask=nmask[:, None] & kmask[None, :], other=0.0).to(tl.float32)

    # linear: acc[n] = b[n] + sum_k w[n, k] * x[k]
    acc = tl.sum(w * xrow[None, :], axis=1)
    bias = tl.load(B_ptr + rN, mask=nmask, other=0.0).to(tl.float32)
    acc = acc + bias

    # torch.maximum(acc, 0)
    acc = tl.maximum(acc, 0.0)
    # nn.Softplus(beta=1, threshold=20): log(1 + exp(x)) for x < 20 else x
    # acc >= 0 here, so exp(acc) is well behaved up to the threshold branch.
    out = tl.where(acc < 20.0, tl.log(tl.exp(acc) + 1.0), acc)

    tl.store(Out_ptr + m * som + rN * soc, out, mask=nmask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.linear1 = nn.Linear(in_features, 512)
        self.softplus = nn.Softplus()

    def forward(self, x):
        x = x.contiguous()
        w = self.linear1.weight.contiguous()
        b = self.linear1.bias.contiguous()

        M, K = x.shape
        N = w.shape[0]

        out = torch.empty((M, N), device=x.device, dtype=torch.float32)
        _fused_linear_relu_softplus[(M,)](
            x, w, b, out,
            M,
            N, K,
            x.stride(0), x.stride(1),
            w.stride(0), w.stride(1),
            out.stride(0), out.stride(1),
        )
        return out
