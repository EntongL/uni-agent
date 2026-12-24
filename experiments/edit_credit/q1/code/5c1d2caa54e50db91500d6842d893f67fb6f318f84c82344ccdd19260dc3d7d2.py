import torch
import triton
import triton.language as tl


@triton.jit
def _all_repeated_kernel(
    x_ptr, out_ptr,
    R,          # repeat amount
    DIM,        # reduction dimension (0 or 1)
    M, N,       # logical (pre-repeat) rows, cols
    OUT_ELEMS,
):
    # Each program handles one output element.
    # Output shape: if DIM==0 -> (N,); if DIM==1 -> (M, R*N)
    idx = tl.program_id(0)
    if idx >= OUT_ELEMS:
        return
    acc = 1  # int32 accumulator
    if DIM == 0:
        # reduce over all rows (batch) -> output cols = N
        ocol = idx
        for m in range(M):
            base = m * N + ocol
            v = tl.load(x_ptr + base).to(tl.int32)
            acc = acc & (v != 0).to(tl.int32)
    else:
        # output rows = M, cols = R*N
        m = idx // (R * N)
        ocol = idx % (R * N)
        n = ocol // R
        base = m * N + n
        v = tl.load(x_ptr + base).to(tl.int32)
        acc = (v != 0).to(tl.int32)
    tl.store(out_ptr + idx, acc.to(tl.int1))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, repeat_interleave_amount, reduction_dim):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.repeat_interleave_amount = repeat_interleave_amount
        self.reduction_dim = reduction_dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape[0], x.shape[1]
        R = self.repeat_interleave_amount
        DIM = self.reduction_dim
        if DIM == 0:
            out_shape = (N,)
            out_elems = N
        else:
            out_shape = (M, R * N)
            out_elems = M * R * N
        out = torch.empty(out_shape, device=x.device, dtype=torch.bool)
        _all_repeated_kernel[(out_elems,)](x, out, R, DIM, M, N, out_elems)
        return out
