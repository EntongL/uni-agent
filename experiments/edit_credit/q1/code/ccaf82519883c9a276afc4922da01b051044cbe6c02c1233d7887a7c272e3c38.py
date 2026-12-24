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

    r128 = tl.arange(0, 128)
    r16 = tl.arange(0, 16)
    kmask = r128 < K
    cmask = r16 < C

    # ---- fc1: acc[n] = sum_k x[m,k] * w1[n,k]  (2D dot, reduce over k) ----
    acc = tl.zeros((128,), dtype=tl.float32)
    for k0 in range(0, K, 32):
        ks = k0 + r128
        ksel = ks < K
        x = tl.load(X_ptr + rm + ks * stride_xk, mask=ksel, other=0.0).to(tl.float32)
        w1 = tl.load(W1_ptr + r128[:, None] * stride_w1k + ks[None, :] * stride_w1n,
                     mask=ksel[None, :], other=0.0).to(tl.float32)
        acc += tl.sum(x[None, :] * w1, axis=1)
    b1 = tl.load(B1_ptr + r128, mask=kmask, other=0.0).to(tl.float32)
    acc = acc + b1

    # relu after bias (nn.Linear applies bias then activation)
    acc = tl.maximum(acc, 0.0)

    # softmax over the N columns (dim=1)
    mx = tl.max(acc, axis=0)
    e = tl.exp(acc - mx)
    s = tl.sum(e, axis=0)
    sm = e / s

    # hardtanh: clamp to [-1, 1]
    h = tl.minimum(tl.maximum(sm, -1.0), 1.0)

    # ---- fc2: out[c] = sum_n w2[c,n] * h[n]  (2D dot, reduce over n) ----
    out = tl.zeros((16,), dtype=tl.float32)
    for n0 in range(0, N, 32):
        ns = n0 + r128
        nsel = ns < N
        w2 = tl.load(W2_ptr + r16[:, None] * stride_w2c + ns[None, :] * stride_w2n,
                     mask=nsel[None, :], other=0.0).to(tl.float32)
        out += tl.sum(w2 * h[None, :], axis=1)
    b2 = tl.load(B2_ptr + r16, mask=cmask, other=0.0).to(tl.float32)
    out = out + b2

    tl.store(Out_ptr + m * stride_om + r16 * stride_oc, out, mask=cmask)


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
