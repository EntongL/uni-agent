import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stack_log_softmax_kernel(
    x_ptr,
    out_ptr,
    N,
    S,
    R,
    C,
    BLOCK_N: tl.constexpr,
):
    # x_cat is [N, S, R, C] (contiguous).  out is [N, S, R, C] (contiguous).
    # Each program handles one (s, r, c) element and reduces over the N axis.
    pid = tl.program_id(0)
    s = pid // (R * C)
    rem = pid % (R * C)
    r = rem // C
    c = rem % C

    n = tl.arange(0, BLOCK_N)
    mask_n = n < N

    # x_cat[n, s, r, c] offset = n*(S*R*C) + s*(R*C) + r*C + c
    base = s * (R * C) + r * C + c
    x = tl.load(x_ptr + n * (S * R * C) + base, mask=mask_n, other=float("-inf"))

    # log_softmax over the N (stacked) axis.
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    denom = tl.sum(e, axis=0)
    out = tl.log(e) - tl.log(denom)

    # out[n, s, r, c] offset = n*(S*R*C) + s*(R*C) + r*C + c  (same as x)
    tl.store(out_ptr + n * (S * R * C) + base, out, mask=mask_n)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self._dev = None

    def npu(self, device):
        # Remember the target device so forward() can move the (list of) input
        # tensors onto it before the Triton kernel runs.
        self._dev = device
        return self

    def forward(self, x):
        dim = self.dim
        N = len(x)
        t0 = x[0]
        ndim = t0.dim()

        # Build the (S, R, C) coordinate system from the input shape.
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

        # Move the input tensors onto the target device if needed.
        if self._dev is not None and t0.device.type == "cpu":
            x = [t.to(self._dev) for t in x]
            t0 = x[0]

        # Build a single contiguous [N, S, R, C] buffer by copying each input
        # tensor into its own slice (no torch.stack / torch.cat).
        x_cat = torch.empty((N, S, R, C), dtype=t0.dtype, device=t0.device)
        for i, t in enumerate(x):
            x_cat[i].copy_(t.reshape(S, R, C))

        out = torch.empty((N, S, R, C), dtype=t0.dtype, device=t0.device)

        BLOCK_N = triton.next_power_of_2(N)
        grid = (S * R * C,)
        _stack_log_softmax_kernel[grid](
            x_cat, out, N, S, R, C,
            BLOCK_N=BLOCK_N,
        )

        # Reshape back to the reference output shape:
        #   t0.shape[:dim] + (N,) + t0.shape[dim:]
        out_shape = list(t0.shape[:dim]) + [N] + list(t0.shape[dim:])
        out = out.reshape(out_shape)
        return out
