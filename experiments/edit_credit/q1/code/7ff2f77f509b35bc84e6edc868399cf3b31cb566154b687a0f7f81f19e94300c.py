import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mul_kernel(x_ptr, idx_ptr, p_ptr, out_ptr,
                       M, N,
                       BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    m = pid_m * BM + tl.arange(0, BM)
    mask_m = m < M

    # indices is [M,1] contiguous int64 -> idx[m] = indices[m, 0]
    idx = tl.load(idx_ptr + m, mask=mask_m, other=0)        # [BM]
    # gather column: xv[m] = x[m, idx[m]]  -> the [M,1] gather_result row
    xv = tl.load(x_ptr + m * N + idx, mask=mask_m, other=0)  # [BM]

    n = tl.arange(0, BN)
    mask_n = n < N
    p = tl.load(p_ptr + n, mask=mask_n, other=0)            # [BN]

    # broadcast [BM] * [BN] -> [BM,BN]  (result[m,n] = x[m,idx[m]] * p[n])
    out = xv[:, None] * p[None, :]
    mask = mask_m[:, None] & mask_n[None, :]
    tl.store(out_ptr + m[:, None] * N + n[None, :], out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, param_dict_shapes):
        super().__init__()
        self.param_dict = nn.ParameterDict(
            {f"param_{i}": nn.Parameter(torch.randn(shape)) for i, shape in enumerate(param_dict_shapes)}
        )
        self.input_size = input_size

    def forward(self, x, indices):
        M, N = x.shape
        out = torch.empty_like(x)
        param_to_use = self.param_dict["param_0"]
        BM = 16
        BN = triton.next_power_of_2(N)
        grid = (triton.cdiv(M, BM),)
        _gather_mul_kernel[grid](x, indices, param_to_use, out, M, N, BM=BM, BN=BN)
        return out
