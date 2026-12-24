import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_diag_kernel(X, Out, M, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    # diagonal element i = X[i, i], only for i < min(M, N)
    is_diag = offs < tl.minimum(M, N)
    x = tl.load(X + offs * N + offs, mask=is_diag, other=0.0)
    isneg = (x == float("-inf")).to(tl.int8)
    tl.store(Out + offs, isneg, mask=is_diag)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor_shape = tuple(tensor_shape)

    def forward(self, x):
        M, N = x.shape
        L = M if M <= N else N
        out = torch.empty(L, dtype=torch.int8, device=x.device)
        BLOCK_SIZE = 16
        grid = (triton.cdiv(L, BLOCK_SIZE),)
        _isneginf_diag_kernel[grid](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(torch.bool)
