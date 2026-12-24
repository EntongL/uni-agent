import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_diag_kernel(X_ptr, OUT_ptr, M, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < M
    # Load diagonal elements x[i, i]
    x = tl.load(X_ptr + offs * N + offs, mask=mask)
    # isneginf: check if element is -inf
    is_neg_inf = (x == float("-inf"))
    tl.store(OUT_ptr + offs, is_neg_inf, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = torch.nn.Parameter(torch.tensor(torch.full(tensor_shape, float("-inf"))))

    def forward(self, x):
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty(M, dtype=torch.bool, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(M)
        grid = (1,)
        _isneginf_diag_kernel[grid](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
