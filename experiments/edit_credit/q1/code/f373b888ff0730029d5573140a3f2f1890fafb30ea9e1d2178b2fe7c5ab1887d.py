import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_scalar_kernel(
    x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
    M, x_stride,
    IH: tl.constexpr, H: tl.constexpr, C: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid
    if row < M:
        xbase = x_ptr + row * x_stride
        # ---- fc1: h_j = relu(sum_i x_i * w1[i, j] + b1_j), j in [0, H) ----
        j = tl.arange(0, H)
        b1 = tl.load(b1_ptr + j)
        acc = tl.zeros((H,), dtype=tl.float32)
        for i in range(IH):
            xv = tl.load(xbase + i)
            wrow = tl.load(w1_ptr + i * H + j)
            acc += xv * wrow
        h = tl.maximum(acc + b1, 0.0)

        # ---- softmax along hidden ----
        m = tl.max(h)
        e = tl.exp(h - m)
        s = e / tl.sum(e)

        # ---- hardtanh: clamp to [-1, 1] ----
        s = tl.minimum(tl.maximum(s, -1.0), 1.0)

        # ---- fc2: out_c = sum_j s_j * w2[j, c] + b2_c, c in [0, C) ----
        c = tl.arange(0, C)
        b2 = tl.load(b2_ptr + c)
        outv = tl.zeros((C,), dtype=tl.float32)
        for j2 in range(H):
            sj = tl.sum(tl.where(j == j2, s, 0.0))
            outv += sj * tl.load(w2_ptr + j2 * C + c)
        outv = outv + b2
        tl.store(out_ptr + row * C + c, outv)


def _launch(x, w1, b1, w2, b2, out, M, IH, H, C):
    grid = (M,)
    _fused_scalar_kernel[grid](
        x, w1, b1, w2, b2, out,
        M, x.stride(0),
        IH=IH, H=H, C=C,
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
