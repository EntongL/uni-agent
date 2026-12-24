import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mul_kernel(
    X_ptr,
    IDX_ptr,
    P_ptr,
    OUT_ptr,
    M,
    N,
    K,
    BLOCK_N: tl.constexpr,
):
    m = tl.program_id(0)
    pid_n = tl.program_id(1)

    base = X_ptr + m * N
    p_base = P_ptr + 0 * N  # param_0 is row 0 of shape (1, N)

    for k in tl.range(0, K, BLOCK_N):
        ks = k + tl.arange(0, BLOCK_N)
        # indices[m, k] : gathered column offset (0..N-1)
        offs = tl.load(IDX_ptr + m * K + ks)
        vals = tl.load(base + offs)
        pvals = tl.load(p_base + offs)
        tl.store(OUT_ptr + m * K + ks, vals * pvals)


class ModelNew(nn.Module):
    def __init__(self, input_size, param_dict_shapes):
        super().__init__()
        self.param_dict = nn.ParameterDict(
            {f"param_{i}": nn.Parameter(torch.randn(shape)) for i, shape in enumerate(param_dict_shapes)}
        )
        self.input_size = input_size

    def forward(self, x, indices):
        x = x.contiguous()
        param0 = self.param_dict["param_0"].contiguous()
        indices = indices.contiguous()

        out = torch.empty_like(indices, dtype=x.dtype)

        M, N = x.shape
        K = indices.shape[1]

        BLOCK_N = 8
        grid = (M, triton.cdiv(K, BLOCK_N))
        _gather_mul_kernel[grid](x, indices, param0, out, M, N, K, BLOCK_N=BLOCK_N)

        return out
