import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stage1(
    X_ptr, W1_ptr, B1_ptr, H_ptr,
    M,
    N: tl.constexpr, K: tl.constexpr,
    stride_xm, stride_xk,
    stride_w1n, stride_w1k,
    stride_hm, stride_hn,
):
    pid = tl.program_id(0)
    m = pid
    rm = m * stride_xm

    rn = tl.arange(0, 32)
    acc = tl.zeros((32,), dtype=tl.float32)
    for k0 in range(0, K, 32):
        ks = k0 + rn
        ksel = ks < K
        x = tl.load(X_ptr + rm + ks * stride_xk, mask=ksel, other=0.0).to(tl.float32)
        w1 = tl.load(W1_ptr + rn * stride_w1k + ks * stride_w1n,
                     mask=ksel, other=0.0).to(tl.float32)
        a = tl.maximum(x * w1, 0.0)
        acc += tl.sum(a, axis=0)
    b1 = tl.load(B1_ptr + rn, mask=rn < N, other=0.0).to(tl.float32)
    acc = acc + b1

    # softmax over the N columns (dim=1)
    mx = tl.max(acc, axis=0)
    e = tl.exp(acc - mx)
    s = tl.sum(e, axis=0)
    sm = e / s
    h = tl.minimum(tl.maximum(sm, -1.0), 1.0)

    tl.store(H_ptr + m * stride_hm + rn * stride_hn, h, mask=rn < N)


@triton.jit
def _stage2(
    H_ptr, W2_ptr, B2_ptr, Out_ptr,
    M,
    N: tl.constexpr, C: tl.constexpr,
    stride_hm, stride_hn,
    stride_w2c, stride_w2n,
    stride_om, stride_oc,
):
    pid = tl.program_id(0)
    m = pid
    rm = m * stride_hm
    rc = tl.arange(0, 32)
    out = tl.zeros((32,), dtype=tl.float32)
    for n0 in range(0, N, 32):
        ns = n0 + rc
        nsel = ns < N
        h = tl.load(H_ptr + rm + ns * stride_hn, mask=nsel, other=0.0).to(tl.float32)
        w2 = tl.load(W2_ptr + rc * stride_w2c + ns * stride_w2n,
                     mask=nsel, other=0.0).to(tl.float32)
        out += tl.sum(w2 * h, axis=0)
    b2 = tl.load(B2_ptr + rc, mask=rc < C, other=0.0).to(tl.float32)
    out = out + b2
    tl.store(Out_ptr + m * stride_om + rc * stride_oc, out, mask=rc < C)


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

        h = torch.empty((M, N), device=x.device, dtype=torch.float32)
        out = torch.empty((M, C), device=x.device, dtype=torch.float32)

        _stage1[(M,)](
            x, w1, b1, h,
            M,
            N, K,
            x.stride(0), x.stride(1),
            w1.stride(0), w1.stride(1),
            h.stride(0), h.stride(1),
        )
        _stage2[(M,)](
            h, w2, b2, out,
            M,
            N, C,
            h.stride(0), h.stride(1),
            w2.stride(0), w2.stride(1),
            out.stride(0), out.stride(1),
        )
        return out
