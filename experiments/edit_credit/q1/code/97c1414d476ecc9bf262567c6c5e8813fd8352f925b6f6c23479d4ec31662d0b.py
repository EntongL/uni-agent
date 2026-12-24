import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mul_kernel(x_ptr, idx_ptr, p_ptr, out_ptr,
                        M, N,
                        BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    m_mask = offs_m < M
    n_mask = offs_n < N

    # load index for each row (indices shape [M,1])
    idx_val = tl.load(idx_ptr + offs_m)
    idx_val = tl.where(m_mask, idx_val, 0)

    xv = tl.load(x_ptr + offs_m[:, None] * N + idx_val[:, None] + offs_n[None, :],
                 mask=m_mask[:, None] & n_mask[None, :], other=0.0)
    pv = tl.load(p_ptr + offs_n, mask=n_mask, other=0.0)
    res = xv * pv[None, :]
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], res,
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, param_dict_shapes):
        super().__init__()
        self.param_dict = nn.ParameterDict(
            {f"param_{i}": nn.Parameter(torch.randn(shape)) for i, shape in enumerate(param_dict_shapes)}
        )
        self.input_size = input_size

    def forward(self, x, indices):
        x = x.contiguous()
        M, N = x.shape
        param = self.param_dict["param_0"].contiguous()
        # Create output as a plain contiguous tensor in the same dtype/shape as x
        # (not empty_like, to avoid inheriting a device mismatch from x).
        out = torch.empty((M, N), dtype=x.dtype)
        BM = 16
        BN = 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _gather_mul_kernel[grid](x, indices, param, out, M, N, BM=BM, BN=BN)
        return out
