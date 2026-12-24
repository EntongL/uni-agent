import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_maxpool1d_kernel(
    x_ptr, out_ptr,
    L,
    C,
    K: tl.constexpr,
    S,
    P,
    D,
    BLOCK_O: tl.constexpr,
):
    n_out = tl.cdiv(L + 2 * P - D * (K - 1), S)
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)

    xbase = x_ptr + (pid_n * C + pid_c) * L
    obase = out_ptr + (pid_n * C + pid_c) * n_out

    oc = tl.arange(0, BLOCK_O)
    kk = tl.arange(0, K)

    for o0 in tl.range(0, n_out, BLOCK_O):
        oc_vec = tl.reshape(o0 + oc, (BLOCK_O,))
        oc_mask = tl.reshape(oc_vec < n_out, (BLOCK_O,))

        # input index [BLOCK_O, K]
        row = tl.reshape(oc_vec * S - P, (BLOCK_O, 1))
        col = tl.reshape(kk * D, (1, K))
        idx = row + col

        mask = oc_mask[:, None] & ((idx >= 0) & (idx < L))
        v = tl.load(xbase + idx, mask=mask, other=float('-inf'))
        v = tl.sqrt(v)
        m = tl.max(v, axis=1)
        m = tl.reshape(m, (BLOCK_O,))

        tl.store(obase + oc_vec, m, mask=oc_mask)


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

        BLOCK_O = 128
        grid = (N, C)
        _sqrt_maxpool1d_kernel[grid](
            x, out, L, C, K, S, P, D,
            BLOCK_O=BLOCK_O,
        )
        return out
