import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_row_kernel(X, Out, N,
                        BLOCK_N_INNER: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    base_ptr = X + row * N

    # Load full row in one go (N <= BLOCK_N_INNER)
    cols = tl.arange(0, BLOCK_N_INNER)
    col_mask = cols < N
    vals = tl.load(base_ptr + cols, mask=col_mask, other=float('-inf'))

    # Numerically stable softmax
    m = tl.max(vals, axis=0)
    e = tl.exp(vals - m)
    s = tl.sum(e, axis=0)
    p = e / s

    out_base = Out + row * N
    tl.store(out_base + cols, p, mask=col_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        detached_x = torch.ops.aten.detach(x)
        shape_det = detached_x.shape
        M_dim = shape_det[0]
        N_dim = shape_det[1]
        contiguous_det = detached_x.contiguous()
        allocated_out = torch.empty((M_dim, N_dim), device=contiguous_det.device, dtype=contiguous_det.dtype)
        chosen_BLOCK_N_INNER = 1 << (N_dim - 1).bit_length() if N_dim > 1 else 1
        launched_program_count_Maxis = M_dim
        _softmax_row_kernel[(launched_program_count_Maxis,)](
            contiguous_det, allocated_out, N_dim,
            BLOCK_N_INNER=chosen_BLOCK_N_INNER,
        )
        return allocated_out
