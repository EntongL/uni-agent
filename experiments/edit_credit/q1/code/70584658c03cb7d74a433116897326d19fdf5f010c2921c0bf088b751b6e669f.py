import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_maxpool1d_kernel(
    x_ptr, out_ptr,
    L,
    C,
    K,
    S,
    P,
    D,
    BLOCK: tl.constexpr,
):
    n_out = tl.cdiv(L + 2 * P - D * (K - 1), S)
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)

    base = x_ptr + (pid_n * C + pid_c) * L
    out_base = out_ptr + (pid_n * C + pid_c) * n_out

    o = tl.arange(0, BLOCK)
    for o0 in tl.range(0, n_out, BLOCK):
        oc = o0 + o  # output index (vector)
        start = oc * S - P  # input start index (vector)

        m = tl.full([BLOCK], float('-inf'), dtype=tl.float32)
        for k in tl.static_range(K):
            idx = start + k * D
            mask = (idx >= 0) & (idx < L)
            v = tl.load(base + idx, mask=mask)
            v = tl.sqrt(v)
            m = tl.maximum(m, v)

        out_mask = oc < n_out
        tl.store(out_base + oc, m, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, stride, padding, dilation):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x):
        N, C, L = x.shape
        K = self.kernel_size
        S = self.stride
        P = self.padding
        D = self.dilation
        n_out = (L + 2 * P - D * (K - 1) - 1) // S + 1

        out = torch.empty((N, C, n_out), device=x.device, dtype=x.dtype)

        BLOCK = 128
        grid = (N, C)
        _sqrt_maxpool1d_kernel[grid](
            x, out, L, C, K, S, P, D,
            BLOCK=BLOCK,
        )
        return out
