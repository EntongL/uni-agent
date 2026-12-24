import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_forward(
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

    r512 = tl.arange(0, 512)
    kmask = r512 < K
    cmask = r512 < C

    # ---- fc1: acc = sum_k relu(x[m,k] * w1[n,k]) + b1[n] ----
    acc = tl.zeros((512,), dtype=tl.float32)
    for k0 in range(0, K, 16):
        ks = k0 + r512
        ksel = ks < K
        x = tl.load(X_ptr + rm + ks * stride_xk, mask=ksel, other=0.0).to(tl.float32)
        w1 = tl.load(W1_ptr + r512 * stride_w1k + ks * stride_w1n,
                     mask=ksel, other=0.0).to(tl.float32)
        a = tl.maximum(x * w1, 0.0)
        acc += tl.sum(a, axis=0)
    b1 = tl.load(B1_ptr + r512, mask=kmask, other=0.0).to(tl.float32)
    acc = acc + b1

    # ---- softmax over the N columns (dim=1) ----
    mx = tl.max(acc, axis=0)
    e = tl.exp(acc - mx)
    s = tl.sum(e, axis=0)
    sm = e / s

    # ---- hardtanh: clamp to [-1, 1] ----
    h = tl.minimum(tl.maximum(sm, -1.0), 1.0)

    # ---- fc2: out[m,c] = sum_n w2[c,n] * h[n] + b2[c] ----
    out = tl.zeros((512,), dtype=tl.float32)
    for n0 in range(0, N, 16):
        ns = n0 + r512
        nsel = ns < N
        w2 = tl.load(W2_ptr + r512 * stride_w2c + ns * stride_w2n,
                     mask=nsel, other=0.0).to(tl.float32)
        hn = tl.sum(tl.where(ns[None, :] == ns[:, None], h[None, :], 0.0), axis=1)
        out += tl.sum(w2 * hn, axis=0)
    b2 = tl.load(B2_ptr + r512, mask=cmask, other=0.0).to(tl.float32)
    out = out + b2

    tl.store(Out_ptr + m * stride_om + r512 * stride_oc, out, mask=cmask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)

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
        _fused_forward[(M,)](
            x, w1, b1, w2, b2, out,
            M,
            N, K, C,
            x.stride(0), x.stride(1),
            w1.stride(0), w1.stride(1),
            w2.stride(0), w2.stride(1),
            out.stride(0), out.stride(1),
        )
        return out
