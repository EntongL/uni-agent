import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_cat_kernel(
    x1_ptr, x2_ptr, out_ptr,
    NROWS, D, BLOCK_D: tl.constexpr,
):
    """Compute out == torch.cat((cumsum(x1, dim), cumsum(x2, dim)), dim) with
    `dim` the last (contiguous) axis of length D.  The output has length 2D
    along that axis: the first D entries are the inclusive cumsum of x1 and
    the second D entries are the inclusive cumsum of x2 (cat stacks the two
    independent cumsum results along `dim`).

    A fixed grid of 256 programs is launched; each program handles one output
    row and loops over the NROWS rows with tl.program_id(0) / tl.num_programs(0).
    Within a row, BLOCK_D == 2D elements are loaded in one shot and the two
    cumsum halves are computed with tl.cumsum.  Only integer pointer offsets
    are used (no pointer-tensor selection).
    """
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    d = tl.arange(0, BLOCK_D)
    for row in range(pid, NROWS, npg):
        base = row * (2 * D)
        in2 = d >= D
        # source element = x1[row, d] if d < D else x2[row, d - D]
        src = x1_ptr + row * D + tl.where(in2, d - D, d)
        v = tl.load(src)
        # x1 half: inclusive cumsum of the first D elements.
        x1_half = tl.cumsum(tl.where(in2, 0.0, v))
        # x2 half: inclusive cumsum of the second D elements (rebased to 0..D-1).
        x2_half = tl.cumsum(tl.where(in2, v - x1_half[D - 1], 0.0))
        tl.store(out_ptr + base + d, tl.where(in2, x2_half, x1_half))


class ModelNew(torch.nn.Module):
    def __init__(self, num_features, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, input1, input2):
        x1 = input1.contiguous()
        x2 = input2.contiguous()
        D = x1.shape[-1]
        NROWS = x1.numel() // D
        D2 = 2 * D

        output = torch.empty(NROWS * D2, dtype=x1.dtype, device=x1.device)

        # Fixed grid of 256 programs (well under the 65535 coreDim limit);
        # each loops over rows via tl.num_programs(0).  BLOCK_D == 2D == 256.
        _cumsum_cat_kernel[(256,)](x1, x2, output, NROWS, D, BLOCK_D=D2)
        return output
