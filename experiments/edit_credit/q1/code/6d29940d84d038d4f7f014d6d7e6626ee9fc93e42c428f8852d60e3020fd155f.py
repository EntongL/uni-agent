import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_mlp_fused(
    X_ptr, W1_ptr, B1_ptr, W2_ptr, B2_ptr, Out_ptr,
    N: tl.constexpr, K: tl.constexpr, C: tl.constexpr,
    sxm, sxk,
    s1n, s1k,
    s2c, s2n,
    som, soc,
):
    m = tl.program_id(0)

    r64 = tl.arange(0, 64)
    r32 = tl.arange(0, 32)
    r16 = tl.arange(0, 16)
    nmask = r64 < N
    cmask = r16 < C

    # fc1: h[n] = b1[n] + sum_k x[m,k] * W1[n,k]
    h = tl.load(B1_ptr + r64, mask=nmask, other=0.0).to(tl.float32)
    for k0 in range(0, K, 32):
        ks = k0 + r32
        xv = tl.load(X_ptr + m * sxm + ks * sxk).to(tl.float32)                 # (32,)
        w1 = tl.load(W1_ptr + r64[:, None] * s1n + ks[None, :] * s1k).to(tl.float32)  # (64,32)
        h += tl.sum(w1 * xv[None, :], axis=1)                                   # (64,)

    # softplus(z) then /2
    z = h
    sp = tl.where(z > 20.0, z, tl.log2(1.0 + tl.exp2(z * 1.4426950408889634)) * 0.6931471805599453)
    sp = sp * 0.5

    # fc2: out[c] = b2[c] + sum_n W2[c,n] * sp[n]
    o = tl.load(B2_ptr + r16, mask=cmask, other=0.0).to(tl.float32)
    for n0 in range(0, N, 16):
        ns = n0 + r16
        w2 = tl.load(W2_ptr + r16[:, None] * s2c + ns[None, :] * s2n).to(tl.float32)  # (16,16)
        sn = tl.sum(tl.where(ns[:, None] == r64[None, :], sp[None, :], 0.0), axis=1)   # (16,)
        o += tl.sum(w2 * sn[None, :], axis=1)                                          # (16,)

    tl.store(Out_ptr + m * som + r16 * soc, o, mask=cmask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = x.contiguous()
        w1 = self.fc1.weight.contiguous()
        b1 = self.fc1.bias.contiguous()
        w2 = self.fc2.weight.contiguous()
        b2 = self.fc2.bias.contiguous()

        M, K = x.shape
        N = w1.shape[0]
        C = w2.shape[0]

        out = torch.empty((M, C), device=x.device, dtype=torch.float32)
        _softplus_mlp_fused[(M,)](
            x, w1, b1, w2, b2, out,
            N, K, C,
            x.stride(0), x.stride(1),
            w1.stride(0), w1.stride(1),
            w2.stride(0), w2.stride(1),
            out.stride(0), out.stride(1),
        )
        return out
