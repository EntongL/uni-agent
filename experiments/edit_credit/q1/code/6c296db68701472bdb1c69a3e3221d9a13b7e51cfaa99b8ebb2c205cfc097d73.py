import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_diag_kernel(Xp, Op, M, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < M
    x = tl.load(Xp + offs * N + offs, mask=mask)
    isneg = (x == float("-inf")).to(tl.int8)
    tl.store(Op + offs, isneg, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor_shape = tensor_shape

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty(M, dtype=torch.int8, device=x.device)
        BLOCK_SIZE = 16
        grid = (triton.cdiv(M, BLOCK_SIZE),)
        _isneginf_diag_kernel[grid](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(-1)


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [get_inputs()[0].shape]
