import torch
import triton
import triton.language as tl


@triton.jit
def _squeeze_diag_kernel(X, Y, N, SD, BLOCK_SIZE: tl.constexpr):
    # Each program extracts one diagonal element i (0..N-1).
    # After dropping all size-1 dims, the tensor is an N x N row-major matrix;
    # diagonal element i lives at flat offset i*SD + i where SD is the stride
    # of the squeezed second (row) dimension.
    pid = tl.program_id(0)
    if pid < N:
        off = pid * SD + pid
        xval = tl.load(X + off)
        tl.store(Y + pid, xval)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        # Squeeze every size-1 dim, then take the diagonal.
        shape = list(x.shape)
        nz = [d for d in shape if d != 1]
        N = nz[0]
        out = torch.empty(N, dtype=x.dtype, device=x.device)
        # Stride of the squeezed row dimension (in elements of the original tensor).
        strides = x.stride()
        nz_strides = [s for s, d in zip(strides, shape) if d != 1]
        SD = nz_strides[0]
        _squeeze_diag_kernel[(N,)](x, out, N, SD, BLOCK_SIZE=1)
        return out
