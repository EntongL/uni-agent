import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stack_log_softmax_kernel(
    base_ptr,
    out_ptr,
    N,
    S,
    R,
    C,
    BLOCK_N: tl.constexpr,
):
    # base_ptr points to a contiguous int64 array of N device base addresses,
    # one per input tensor.  Each input tensor is contiguous with shape
    # (S, R, C).  out is a contiguous tensor of shape (N, S, R, C).
    #
    # Each program handles one (s, r, c) element and reduces over the N axis.
    pid = tl.program_id(0)
    s = pid // (R * C)
    rem = pid % (R * C)
    r = rem // C
    c = rem % C

    n = tl.arange(0, BLOCK_N)
    mask_n = n < N

    # Per-tensor base address (int64) for each n.
    base = tl.load(base_ptr + n, mask=mask_n, other=0)
    # Element offset within each (S, R, C) tensor.
    off = s * (R * C) + r * C + c

    # Gather x[n, s, r, c] from the n-th input tensor.
    x = tl.load(base + off, mask=mask_n, other=float("-inf"))

    # log_softmax over the N (stacked) axis.
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    denom = tl.sum(e, axis=0)
    out = tl.log(e) - tl.log(denom)

    # out[n, s, r, c] offset = n*(S*R*C) + s*(R*C) + r*C + c
    tl.store(out_ptr + n * (S * R * C) + off, out, mask=mask_n)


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

        # Collect the device base address of each input tensor into a single
        # contiguous int64 array (on the same device) so the Triton kernel can
        # gather across the N separate tensors without torch.stack / torch.cat
        # / a Python loop over the tensors.
        base = torch.tensor(
            [t.data_ptr() for t in x], dtype=torch.int64, device=t0.device
        )
        out = torch.empty((N, S, R, C), dtype=t0.dtype, device=t0.device)

        BLOCK_N = triton.next_power_of_2(N)
        grid = (S * R * C,)
        _stack_log_softmax_kernel[grid](
            base, out, N, S, R, C,
            BLOCK_N=BLOCK_N,
        )

        # Reshape back to the reference output shape:
        #   t0.shape[:dim] + (N,) + t0.shape[dim:]
        out_shape = list(t0.shape[:dim]) + [N] + list(t0.shape[dim:])
        out = out.reshape(out_shape)
        return out
