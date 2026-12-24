import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(X, Mean, Out, N, M, NBLK, MBLK,
                         mean_dim: tl.constexpr):
    # X is 4D [batch, channels, height, width], flattened to [N, M]
    # where N = batch*channels, M = height*width
    # mean over dim mean_dim of the flattened tensor
    pid = tl.program_id(0)
    if mean_dim == 1:
        # reduce over M (flattened spatial), output shape [N]
        n = pid
        if n < N:
            offs_m = tl.arange(0, MBLK)
            acc = tl.zeros([MBLK], dtype=tl.float32)
            cnt = tl.zeros([MBLK], dtype=tl.float32)
            for start in range(0, M, MBLK):
                mask = (start + offs_m) < M
                v = tl.load(X + n * M + start + offs_m, mask=mask, other=0.0)
                acc += v
                cnt += tl.where(mask, 1.0, 0.0)
            result = acc / cnt
            mval = tl.load(Mean)
            tl.store(Out + n, result + mval)
    else:
        # mean_dim == 0: reduce over N, output shape [M]
        m = pid
        if m < M:
            offs_n = tl.arange(0, NBLK)
            acc = tl.zeros([NBLK], dtype=tl.float32)
            cnt = tl.zeros([NBLK], dtype=tl.float32)
            for start in range(0, N, NBLK):
                mask = (start + offs_n) < N
                v = tl.load(X + (start + offs_n) * M + m, mask=mask, other=0.0)
                acc += v
                cnt += tl.where(mask, 1.0, 0.0)
            result = tl.sum(acc) / tl.sum(cnt)
            mval = tl.load(Mean)
            tl.store(Out + m, result + mval)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        # flatten to 2D: [prod(dims before last two... actually nn.Flatten default)
        # nn.Flatten() flattens to [batch, -1]
        batch = shape[0]
        rest = x.numel() // batch
        x2 = x.view(batch, rest)
        # Now x2 is [batch, rest]. mean_dim refers to the flattened tensor dims.
        # Flattened tensor has shape [batch, rest] (2D).
        # mean_dim=1 -> reduce over rest, output [batch]
        # mean_dim=0 -> reduce over batch, output [rest]
        if self.mean_dim == 1:
            out_shape = [batch]
            N, M = batch, rest
        else:
            out_shape = [rest]
            N, M = batch, rest
        out = torch.empty(out_shape, device=x.device, dtype=torch.float32)
        if self.mean_dim == 1:
            grid = (batch,)
            _flatten_mean_kernel[grid](
                x2, self.mean, out, N, M, 32, 256,
                mean_dim=self.mean_dim,
            )
        else:
            grid = (rest,)
            _flatten_mean_kernel[grid](
                x2, self.mean, out, N, M, 32, 256,
                mean_dim=self.mean_dim,
            )
        return out
