import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_elu_hardshrink_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    K,
    stride_xm, stride_xk,
    stride_wk, stride_wn,
):
    m = tl.program_id(0)
    n = tl.program_id(1)

    xrow = x_ptr + m * stride_xm
    wcol = w_ptr + n * stride_wn
    xb = tl.load(xrow)
    wb = tl.load(wcol)
    acc = tl.sum(xb * wb)

    # F.linear: out = x @ W^T + b
    acc = acc + tl.load(b_ptr + n)

    # ELU(x) = x if x > 0 else expm1(x)
    acc = tl.where(acc > 0.0, acc, tl.exp(acc) - 1.0)
    # Hardshrink(x) = x if |x| > 0.5 else 0
    acc = tl.where(tl.abs(acc) > 0.5, acc, 0.0)

    tl.store(out_ptr + m * tl.num_programs(1) + n, acc)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.w = torch.randn(out_features, in_features)
        self.b = torch.zeros(out_features)

    def forward(self, x):
        x2 = x.contiguous()
        M, K = x2.shape
        N = self.out_features
        w = self.w.to(x2.device)
        b = self.b.to(x2.device)
        out = torch.empty((M, N), dtype=torch.float32, device=x2.device)

        grid = (M, N)
        _linear_elu_hardshrink_kernel[grid](
            x2, w, b, out,
            K,
            x2.stride(0), x2.stride(1),
            w.stride(0), w.stride(1),
        )
        return out


def get_inputs():
    return [torch.randn(16, 2048)]


def get_init_inputs():
    return [2048, 1024]
