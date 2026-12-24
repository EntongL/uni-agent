import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_diag_kernel(x_ptr, out_ptr,
                          stride_m, stride_n,
                          M, N, K,
                          BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x_ptr += offs
    mask = offs < K
    val = tl.load(x_ptr, mask=mask)
    isneg = (val == float("-inf")).to(tl.int8)
    tl.store(out_ptr + offs, isneg, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = torch.nn.Parameter(torch.tensor(torch.full(tensor_shape, float("-inf"))))

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        K = min(M, N)
        out = torch.empty((K,), dtype=torch.int8, device=x.device)
        BLOCK_SIZE = max(1, triton.next_power_of_2(K))
        grid = (triton.cdiv(K, BLOCK_SIZE),)
        _isneginf_diag_kernel[grid](x, out, x.stride(0), x.stride(1), M, N, K, BLOCK_SIZE=BLOCK_SIZE)
        return out
