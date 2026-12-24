import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ri_cumsum_generic_kernel(
    x_ptr, out_ptr,
    R: tl.constexpr,
    N0: tl.constexpr,          # shape[0] of input x
    N1: tl.constexpr,          # shape[1] of input x
    S0: tl.constexpr,          # stride of input x along axis 0
    S1: tl.constexpr,          # stride of input x along axis 1
    T0: tl.constexpr,          # shape[0] of output (after repeat_interleave)
    T1: tl.constexpr,          # shape[1] of output
    O0: tl.constexpr,          # stride of output along axis 0
    O1: tl.constexpr,          # stride of output along axis 1
    CUMDIM: tl.constexpr,      # axis over which to cumsum (in output space)
    RIAXIS: tl.constexpr,      # axis of repeat_interleave (in input space)
    BLOCK_N0: tl.constexpr,
    BLOCK_N1: tl.constexpr,
):
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    o0 = pid0 * BLOCK_N0 + tl.arange(0, BLOCK_N0)
    o1 = pid1 * BLOCK_N1 + tl.arange(0, BLOCK_N1)
    # Inverse map: output (t0,t1) -> input (n0,n1)
    # repeat_interleave(R, axis=RIAXIS): t_ax = n_ax*R + (t_ax % R), n_ax = t_ax // R
    if RIAXIS == 0:
        n0 = o0 // R
        n1 = o1
        x_off = n0 * S0 + n1 * S1
    else:
        n0 = o0
        n1 = o1 // R
        x_off = n0 * S0 + n1 * S1
    # Cumulative axis in output space: sum over the lower-bounded output index.
    if CUMDIM == 0:
        # sum over s0 <= o0
        n0c = tl.where(RIAXIS == 0, o0 // R, o0)
        n1c = o1
        m0 = o0 >= 0
        m1 = (n0c < N0) & (n1c < N1)
        mask = m0[:, None] & m1[None, :]
        xoff = n0c[:, None] * S0 + n1c[None, :] * S1
        out_off = o0[:, None] * O0 + o1[None, :] * O1
    else:
        # sum over s1 <= o1
        n0c = o0
        n1c = tl.where(RIAXIS == 1, o1 // R, o1)
        m0 = (n0c < N0)
        m1 = o1 >= 0
        mask = m0[:, None] & m1[None, :]
        xoff = n0c[:, None] * S0 + n1c[None, :] * S1
        out_off = o0[:, None] * O0 + o1[None, :] * O1
    acc = tl.zeros((BLOCK_N0, BLOCK_N1), dtype=x_ptr.dtype.element_ty)
    for s in range(0, (T0 if CUMDIM == 0 else T1)):
        if CUMDIM == 0:
            n0s = tl.where(RIAXIS == 0, s // R, s)
            n1s = o1
            s0ok = n0s < N0
            s1ok = n1s < N1
            ok = s0ok[:, None] & s1ok[None, :]
            soff = n0s[:, None] * S0 + n1s[None, :] * S1
        else:
            n0s = o0
            n1s = tl.where(RIAXIS == 1, s // R, s)
            s0ok = n0s < N0
            s1ok = n1s < N1
            ok = s0ok[:, None] & s1ok[None, :]
            soff = n0s[:, None] * S0 + n1s[None, :] * S1
        val = tl.load(x_ptr + soff, mask=ok, other=0.0)
        if CUMDIM == 0:
            hit = (s <= o0)[:, None] & mask
        else:
            hit = (s <= o1)[None, :] & mask
        acc += tl.where(hit, val, 0.0)
    tl.store(out_ptr + out_off, acc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeats, cumulative_dims, cumul_exclusive, input_shape):
        super().__init__()
        self.repeats = repeats
        self.cumulative_dims = cumulative_dims
        self.cumul_exclusive = cumul_exclusive
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        R = self.repeats
        N0, N1 = x.shape[0], x.shape[1]
        # output shape after repeat_interleave on cumulative_dims
        T0 = N0 * R if self.cumulative_dims == 0 else N0
        T1 = N1 * R if self.cumulative_dims == 1 else N1
        out = torch.empty((T0, T1), dtype=x.dtype, device=x.device)
        O0 = T1
        O1 = 1
        S0 = N1
        S1 = 1
        BLOCK_N0 = 64
        BLOCK_N1 = 64
        grid = (triton.cdiv(T0, BLOCK_N0), triton.cdiv(T1, BLOCK_N1))
        _ri_cumsum_generic_kernel[grid](
            x, out,
            R=R, N0=N0, N1=N1, S0=S0, S1=S1,
            T0=T0, T1=T1, O0=O0, O1=O1,
            CUMDIM=self.cumul_exclusive, RIAXIS=self.cumulative_dims,
            BLOCK_N0=BLOCK_N0, BLOCK_N1=BLOCK_N1,
        )
        return out
