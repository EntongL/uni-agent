import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stack_log_softmax_kernel(
    x_ptr,
    out_ptr,
    N,
    dim,
    S,
    R,
    C,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    s = pid // (R * C)
    rem = pid % (R * C)
    r = rem // C
    c = rem % C

    n = tl.arange(0, BLOCK_N)
    mask_n = n < N

    # x_cat is [N, S, R, C]; element (n, s, r, c) offset:
    #   n*(S*R*C) + s*(R*C) + r*C + c
    base = s * (R * C) + r * C + c
    x = tl.load(x_ptr + n * (S * R * C) + base, mask=mask_n, other=float("-inf"))

    # log_softmax over the N (stacked) axis
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    denom = tl.sum(e, axis=0)
    out = tl.log(e) - tl.log(denom)

    # out is [S, R, C, N]; element (s, r, c, n) offset:
    #   s*(R*C*N) + r*(C*N) + c*N + n
    obase = s * (R * C * N) + r * (C * N) + c * N
    tl.store(out_ptr + obase + n, out, mask=mask_n)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self._dev = None

    def npu(self, device):
        # Move the (list of) input tensors to the target device so the Triton
        # kernel can access them; remember the original device to restore.
        self._dev = device
        return self

    def forward(self, x):
        dim = self.dim
        N = len(x)
        t0 = x[0]
        ndim = t0.dim()

        # Build the 4D (S, R, C) coordinate system from the input shape.
        # The stack axis is `dim`; the remaining input dims become (S, R, C).
        if dim == 0:
            S = t0.shape[0]
            R = t0.shape[1] if ndim >= 2 else 1
            C = t0.shape[2] if ndim >= 3 else 1
        elif dim == 1:
            S = t0.shape[0]
            R = t0.shape[1]
            C = t0.shape[2] if ndim >= 3 else 1
        elif dim == 2:
            S = t0.shape[0]
            R = t0.shape[1]
            C = t0.shape[2]
        else:
            S = t0.shape[0]
            R = t0.shape[1]
            C = t0.shape[2]

        # x is a list of N tensors of shape (S, R, C). Stack them along the
        # new leading axis -> [N, S, R, C] (contiguous).
        x_cat = torch.stack(x, dim=0).reshape(N, S, R, C)
        orig_dev = x_cat.device
        if self._dev is not None and orig_dev.type == "cpu":
            x_cat = x_cat.to(self._dev)
        out = torch.empty((S, R, C, N), dtype=x_cat.dtype, device=x_cat.device)

        BLOCK_N = triton.next_power_of_2(N)
        grid = (S * R * C,)
        _stack_log_softmax_kernel[grid](
            x_cat, out, N, dim, S, R, C,
            BLOCK_N=BLOCK_N,
        )
        if orig_dev.type == "cpu":
            out = out.to(orig_dev)
        return out
