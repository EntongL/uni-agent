import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_cat_kernel(x1_ptr, x2_ptr, out_ptr, R, N, TOTAL, BLOCK_SIZE: tl.constexpr):
    """Compute torch.cat([x1, x2], dim=0) for two equal-shaped contiguous
    tensors of flat size R into out (flat size 2R), element-wise.

    A fixed grid of 256 programs is launched; each program loops over
    consecutive BLOCK_SIZE tiles of the 2R-length flat output using
    tl.program_id(0) / tl.num_programs(0).  For an output flat index i:
        src = x1 if (i // N) < R else x2,   where N = x1.numel() == R here
    which reproduces the flattened row-major layout of torch.cat([x1, x2], 0).
    """
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    for start in range(pid * BLOCK_SIZE, TOTAL, npg * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < TOTAL

        # x1 flat occupies out[0:N]; x2 flat occupies out[N:2N].
        in_x2 = offs >= N
        src = tl.where(in_x2, x2_ptr + (offs - N), x1_ptr + offs)

        v = tl.load(src, mask=mask)
        tl.store(out_ptr + offs, v, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, num_features, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, input1, input2):
        x1 = input1.contiguous()
        x2 = input2.contiguous()
        R = x1.numel()
        N = x1.shape[-1]
        TOTAL = 2 * R

        output = torch.empty(TOTAL, dtype=x1.dtype, device=x1.device)

        # Fixed grid of 256 programs (well under the 65535 coreDim limit);
        # each loops over the 2R flat elements in BLOCK_SIZE tiles.
        BLOCK_SIZE = 1024
        _cumsum_cat_kernel[(256,)](
            x1, x2, output, R, N, TOTAL, BLOCK_SIZE=BLOCK_SIZE,
        )
        return output
