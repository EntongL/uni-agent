import torch
import triton
import triton.language as tl


@triton.jit
def _all_acos_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row.to(tl.int64) * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + base + offs, mask=mask, other=1.0)
    # torch.all(x, dim=1): a row is "all true" iff no element is zero.
    # Non-zero elements contribute 1, masked lanes contribute 1 (identity).
    # all_true = (sum == N).
    nonzero = (x != 0.0).to(tl.float32)
    s = tl.sum(nonzero, axis=0)
    all_true = (s >= N)
    # torch.acos on the reduced bool: acos(1)=0, acos(0)=pi/2.
    out = tl.where(all_true, 0.0, 1.5707963267948966)
    tl.store(Y + row, out)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[self.input_shape]
        R = x.numel() // N
        y = torch.empty(R, device=x.device, dtype=torch.float32)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _all_acos_kernel[(R,)](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
