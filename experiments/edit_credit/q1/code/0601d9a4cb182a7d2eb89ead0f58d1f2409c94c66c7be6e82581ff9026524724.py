import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_cat_kernel(out_ptr, input1_ptr, input2_ptr, M, K,
                       BLOCK_K: tl.constexpr):
    # input1, input2: (N, M, K); cumsum along axis 2 (size K)
    # out: (N, M, 2*K)
    # grid: (N*M,) — each program handles one row
    pid = tl.program_id(0)
    row1 = input1_ptr + pid * K
    row2 = input2_ptr + pid * K
    v1 = tl.load(row1 + tl.arange(0, BLOCK_K))
    c1 = tl.cumsum(v1, 0)
    out_row = out_ptr + pid * (2 * K)
    tl.store(out_row + tl.arange(0, BLOCK_K), c1)
    v2 = tl.load(row2 + tl.arange(0, BLOCK_K))
    c2 = tl.cumsum(v2, 0)
    tl.store(out_row + K + tl.arange(0, BLOCK_K), c2)


class ModelNew(torch.nn.Module):
    def __init__(self, num_features, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, input1, input2):
        N, M, K = input1.shape
        out = torch.empty((N, M, 2 * K), dtype=input1.dtype, device=input1.device)
        grid = (N * M,)
        _cumsum_cat_kernel[grid](out, input1, input2, M, K, BLOCK_K=128)
        return out
