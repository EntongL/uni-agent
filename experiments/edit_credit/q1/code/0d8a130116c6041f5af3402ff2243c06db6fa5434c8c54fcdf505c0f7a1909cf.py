import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_tan_kernel(
    X, Y,
    n_elem,
    R,
    dim0,
    T_in,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem

    # full output row-major coordinate of element offs (rank reconstructed in-kernel)
    d0 = offs % (R * T_in)
    rem = offs // (R * T_in)
    e0 = rem % T_in
    r = rem // T_in

    # source (pre-repeat) flat index
    src_d0 = d0 // R
    j = d0 % R
    src_e0 = e0 - j * T_in
    src_idx = (r // T_in) * (src_d0 * T_in + src_e0) + (r % T_in)

    v = tl.load(X + src_idx, mask=mask)
    y = tl.sin(v) / tl.cos(v)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_interleave_values, repeat_interleave_dim):
        super().__init__()
        self.repeat_interleave_values = repeat_interleave_values
        self.repeat_interleave_dim = repeat_interleave_dim

    def forward(self, x):
        R = int(self.repeat_interleave_values)
        dim = int(self.repeat_interleave_dim)

        # reference semantics: torch.repeat_interleave(x, R, dim) then torch.tan(x)
        ref = torch.repeat_interleave(x, R, dim)
        T_in = int(ref.shape[dim])
        n_elem = int(ref.numel())
        xflat = x.reshape(-1)
        yflat = torch.empty((n_elem,), dtype=x.dtype, device=x.device)

        BLOCK_SIZE = 256
        _repeat_interleave_tan_kernel[(triton.cdiv(n_elem, BLOCK_SIZE),)](
            xflat, yflat, n_elem, R, dim, T_in,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return yflat.reshape(ref.shape)
