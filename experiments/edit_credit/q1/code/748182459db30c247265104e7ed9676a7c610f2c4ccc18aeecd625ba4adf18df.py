import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bucketize_logical_and_kernel(
    x_ptr, y_ptr, bnd_ptr, out_ptr,
    numel, NB, b0_scalar,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel

    xb_sum = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
    yb_sum = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)

    x_vec = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y_vec = tl.load(y_ptr + offs, mask=mask, other=0.0)

    for j in range(0, NB):
        bj = tl.load(bnd_ptr + j)
        xb_sum += tl.where(x_vec >= bj, 1, 0)
        yb_sum += tl.where(y_vec >= bj, 1, 0)

    same_bucket = (xb_sum == yb_sum)
    ge_b0 = (x_vec >= b0_scalar)
    result = tl.logical_and(same_bucket, ge_b0)

    tl.store(out_ptr + offs, tl.where(mask, result, False))


class ModelNew(nn.Module):
    def __init__(self, input_shape, boundaries):
        super().__init__()
        self.boundaries = nn.Parameter(torch.tensor(boundaries, dtype=torch.float32), requires_grad=False)

    def forward(self, x, y):
        xflat = x.reshape(-1).to(torch.float32).contiguous()
        yflat = y.reshape(-1).to(torch.float32).contiguous()
        numel = xflat.numel()
        NB = int(self.boundaries.numel())
        bnd = self.boundaries.reshape(-1).to(torch.float32).contiguous()
        b0 = float(self.boundaries.reshape(-1)[0].item())

        out = torch.empty(numel, dtype=torch.bool, device=x.device)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _bucketize_logical_and_kernel[grid](
            xflat, yflat, bnd, out,
            numel, NB, b0,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out.view(x.shape)


if __name__ == "__main__":
    input_shape = (128, 512)
    boundaries = [0.0, 0.5, 1.0, 1.5, 2.0]
    torch.manual_seed(0)
    base_x = torch.randn(input_shape) * 1.6 - 0.3
    base_y = torch.randn(input_shape) * 1.6 - 0.3

    class _Ref(nn.Module):
        def __init__(self, input_shape, boundaries):
            super().__init__()
            self.boundaries = nn.Parameter(torch.tensor(boundaries, dtype=torch.float32), requires_grad=False)

        def forward(self, x, y):
            xb = torch.bucketize(x, self.boundaries)
            yb = torch.bucketize(y, self.boundaries)
            return torch.logical_and(xb == yb, xb > 0)

    # randomized many-trial sweep over device availability
    ref = _Ref(input_shape, boundaries)
    mine = ModelNew(input_shape, boundaries)
    worst = 0
    for t in range(30):
        xs = torch.randn(input_shape) * (0.2 + 2.5 * torch.rand(())) - 1.2
        ys = torch.randn(input_shape) * (0.2 + 2.5 * torch.rand(())) - 1.2
        rr = ref(xs, ys)
        rn = mine(xs, ys)
        mm = int((rr != rn).sum().item())
        worst = max(worst, mm)
    print("worst mismatch over 30 random trials:", worst, "of", rr.numel())
    print("dtypes", rr.dtype, rn.dtype, "shapes", tuple(rr.shape), tuple(rn.shape))
