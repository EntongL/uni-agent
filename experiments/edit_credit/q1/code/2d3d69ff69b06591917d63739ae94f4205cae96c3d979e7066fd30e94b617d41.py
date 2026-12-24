import torch
import triton
import triton.language as tl


@triton.jit
def _all_repeated_kernel(
    x_ptr, out_ptr,
    R,          # repeat amount
    DIM,        # reduction dimension (0 or 1)
    M, N,       # logical (pre-repeat) rows, cols
    BLOCK: tl.constexpr,
):
    # Each program handles one output element.
    # Output shape: if DIM==0 -> (R*M, N); if DIM==1 -> (M, R*N)
    idx = tl.program_id(0)
    if DIM == 0:
        # output rows = R*M, cols = N
        orows = R * M
        ocol = idx % N
        orow = idx // N
        m = orow // R
        base = m * N + ocol
        val = tl.load(x_ptr + base).to(tl.int32)
        result = val != 0
        for r in range(R - 1):
            v = tl.load(x_ptr + base).to(tl.int32)
            result = result & (v != 0)
    else:
        # output rows = M, cols = R*N
        m = idx // (R * N)
        ocol = idx % (R * N)
        n = ocol // R
        base = m * N + n
        val = tl.load(x_ptr + base).to(tl.int32)
        result = val != 0
        for r in range(R - 1):
            v = tl.load(x_ptr + base).to(tl.int32)
            result = result & (v != 0)
    tl.store(out_ptr + idx, result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, repeat_interleave_amount, reduction_dim):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.repeat_interleave_amount = repeat_interleave_amount
        self.reduction_dim = reduction_dim

    def forward(self, x):
        x = x.contiguous()
        if x.dim() == 1:
            M, N = 1, x.shape[0]
        else:
            M, N = x.shape[0], x.shape[1]
        R = self.repeat_interleave_amount
        DIM = self.reduction_dim
        if DIM == 0:
            out_rows, out_cols = R * M, N
        else:
            out_rows, out_cols = M, R * N
        out = torch.empty((out_rows, out_cols), device=x.device, dtype=torch.bool)
        total = out_rows * out_cols
        _all_repeated_kernel[(total,)](
            x, out, R, DIM, M, N, BLOCK=1
        )
        if x.dim() == 1:
            return out[0] if out_rows == 1 else out.reshape(-1)
        return out
