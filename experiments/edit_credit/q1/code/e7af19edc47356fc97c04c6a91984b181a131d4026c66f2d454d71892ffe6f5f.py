import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_cat_kernel(
    x1_ptr,
    x2_ptr,
    out_ptr,
    R,
    N,
    BLOCK_N: tl.constexpr,
):
    """Compute torch.cat([x1, x2], dim=0) for two equal-shaped contiguous
    tensors of flat size N, written into out (flat size 2N) in row-major order.

        out[0:N]   = x1
        out[N:2N]  = x2

    Each program handles one contiguous row of N elements; the first R rows
    copy x1 (rows 0..R-1) and the remaining R rows copy x2 (rows R..2R-1),
    which is exactly the flattened layout of torch.cat([x1, x2], dim=0).
    """
    pid = tl.program_id(0)
    d = tl.arange(0, BLOCK_N)
    mask = d < N

    if pid < R:
        src = x1_ptr + pid * N + d
    else:
        src = x2_ptr + (pid - R) * N + d

    v = tl.load(src, mask=mask)
    tl.store(out_ptr + pid * N + d, v, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, num_features, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, input1, input2):
        x1 = input1.contiguous()
        x2 = input2.contiguous()
        R = x1.numel()
        N = x1.shape[-1]
        R2 = 2 * R

        output = torch.empty(2 * R, dtype=x1.dtype, device=x1.device)

        BLOCK_N = triton.next_power_of_2(N)
        _cumsum_cat_kernel[(R2,)](
            x1, x2, output,
            R, N,
            BLOCK_N=BLOCK_N,
        )
        return output
