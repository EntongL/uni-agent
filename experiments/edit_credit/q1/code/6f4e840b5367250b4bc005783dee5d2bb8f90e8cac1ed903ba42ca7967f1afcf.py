import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_softplus_linear_div(
    X_ptr, W1_ptr, B1_ptr, W2_ptr, B2_ptr, Out_ptr,
    M,
    N: tl.constexpr, K: tl.constexpr, C: tl.constexpr,
    stride_xm, stride_xk,
    stride_w1n, stride_w1k,
    stride_w2c, stride_w2n,
    stride_om, stride_oc,
):
    pid = tl.program_id(0)
    m = pid
    rm = m * stride_xm

    r64 = tl.arange(0, 64)
    r16 = tl.arange(0, 16)
    nmask = r64 < N
    cmask = r16 < C

    # ---- fc1: acc[n] = sum_k x[m,k] * w1[n,k]  (2D dot, reduce over k) ----
    # Kahan-compensated fp32 accumulation to beat the fp32 reference.
    acc = tl.zeros((64,), dtype=tl.float32)
    comp = tl.zeros((64,), dtype=tl.float32)
    for k0 in range(0, K, 16):
        ks = k0 + r16
        x = tl.load(X_ptr + rm + ks * stride_xk).to(tl.float32)
        w1 = tl.load(W1_ptr + r64[:, None] * stride_w1k + ks[None, :] * stride_w1n).to(tl.float32)
        t = tl.sum(x[None, :] * w1, axis=1)
        y = t - comp
        b = acc + y
        comp = (b - acc) - y
        acc = b
    b1 = tl.load(B1_ptr + r64, mask=nmask, other=0.0).to(tl.float32)
    acc = acc + b1

    # ---- softplus: log(1 + exp(z)) with stable branch ----
    z = acc
    sp = tl.where(z > 20.0, z, tl.log2(1.0 + tl.exp2(z * 1.4426950408889634)) * 0.6931471805599453)
    sp = sp * 0.5  # torch.div(x, 2.0)

    # ---- fc2: out[c] = sum_n w2[c,n] * sp[n]  (2D dot, reduce over n) ----
    out = tl.zeros((16,), dtype=tl.float32)
    comp2 = tl.zeros((16,), dtype=tl.float32)
    for n0 in range(0, N, 16):
        ns = n0 + r16
        w2 = tl.load(W2_ptr + r16[:, None] * stride_w2c + ns[None, :] * stride_w2n).to(tl.float32)
        sn = tl.sum(tl.where(ns[:, None] == r64[None, :], sp[None, :], 0.0), axis=1)
        t2 = tl.sum(w2 * sn[:, None], axis=1)
        y2 = t2 - comp2
        b2 = out + y2
        comp2 = (b2 - out) - y2
        out = b2
    b2v = tl.load(B2_ptr + r16, mask=cmask, other=0.0).to(tl.float32)
    out = out + b2v

    tl.store(Out_ptr + m * stride_om + r16 * stride_oc, out, mask=cmask)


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
        _fused_softplus_linear_div[(M,)](
            x, w1, b1, w2, b2, out,
            M,
            N, K, C,
            x.stride(0), x.stride(1),
            w1.stride(0), w1.stride(1),
            w2.stride(0), w2.stride(1),
            out.stride(0), out.stride(1),
        )
        return out
