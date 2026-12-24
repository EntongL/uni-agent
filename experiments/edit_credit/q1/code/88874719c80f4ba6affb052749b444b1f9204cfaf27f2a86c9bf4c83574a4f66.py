import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(
    x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
    M, x_stride,
    IH: tl.constexpr, H: tl.constexpr, C: tl.constexpr,
    BM: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    row_off = pid * BM + tl.arange(0, BM)
    row_mask = row_off < M

    # ---- fc1: [BM, H] = relu(x @ w1.T + b1) ----
    acc1 = tl.zeros((BM, H), dtype=tl.float32)
    for k in range(0, IH, BK):
        a = tl.load(x_ptr + row_off[:, None] * x_stride
                    + (k + tl.arange(0, BK))[None, :],
                    mask=row_mask[:, None], other=0.0)
        w = tl.load(w1_ptr + (k + tl.arange(0, BK))[:, None] * H
                    + tl.arange(0, H)[None, :])
        acc1 += tl.dot(a, w)
    b1 = tl.load(b1_ptr + tl.arange(0, H))
    h = tl.maximum(acc1 + b1[None, :], 0.0)

    # ---- softmax along hidden (axis 1) ----
    row_max = tl.max(h, axis=1)
    exp = tl.exp(h - row_max[:, None])
    denom = tl.sum(exp, axis=1)
    s = exp / denom[:, None]

    # ---- hardtanh: clamp to [-1, 1] ----
    s = tl.minimum(tl.maximum(s, -1.0), 1.0)

    # ---- fc2: out[BM, C] = s @ w2.T + b2 ----
    w2 = tl.load(w2_ptr + tl.arange(0, H)[:, None] * C
                 + tl.arange(0, C)[None, :])
    out = tl.dot(s, w2)
    b2 = tl.load(b2_ptr + tl.arange(0, C))
    out = out + b2[None, :]
    tl.store(out_ptr + row_off[:, None] * C + tl.arange(0, C)[None, :],
             out, mask=row_mask[:, None])


def _launch(x, w1, b1, w2, b2, out, M, IH, H, C):
    grid = (triton.cdiv(M, 16),)
    _fused_kernel[grid](
        x, w1, b1, w2, b2, out,
        M, x.stride(0),
        IH=IH, H=H, C=C,
        BM=16, BK=128,
        num_warps=8,
    )


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        IH, H, C = self.input_size, self.hidden_size, self.num_classes
        dev = x.device
        w1 = torch.randn(IH, H, device=dev)
        b1 = torch.zeros(H, device=dev)
        w2 = torch.randn(H, C, device=dev)
        b2 = torch.zeros(C, device=dev)
        out = torch.empty((M, C), dtype=torch.float32, device=dev)
        _launch(x, w1, b1, w2, b2, out, M, IH, H, C)
        return out
