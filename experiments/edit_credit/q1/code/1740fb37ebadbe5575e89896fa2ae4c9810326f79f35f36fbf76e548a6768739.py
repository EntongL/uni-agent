import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_kernel(X, Out, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    # tanh approximation of GELU
    inner = 0.7978845608028654 * (x + 0.044715 * x * x * x)
    t = tl.exp(-2.0 * inner * inner)
    y = 0.5 * x * (1.0 + t)
    tl.store(Out + offs, y, mask=mask)


@triton.jit
def _cross_entropy_kernel(Gelu, Target, Loss, C, N, BLOCK: tl.constexpr):
    # one program per spatial position (n = b * H * W)
    n = tl.program_id(0)
    b = n // N
    spatial = n % N
    offs = tl.arange(0, BLOCK)
    mask = offs < C
    logits = tl.load(Gelu + (b * C + offs) * N + spatial, mask=mask, other=float('-inf'))
    target = tl.load(Target + n)
    tmask = (offs == target) & mask
    maxlogit = tl.max(logits, axis=0)
    exp = tl.exp(logits - maxlogit)
    sumexp = tl.sum(exp, axis=0)
    logsumexp = maxlogit + tl.log(sumexp)
    target_logit = tl.sum(tl.where(tmask, logits, 0.0), axis=0)
    loss_val = logsumexp - target_logit
    tl.store(Loss + n, loss_val)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x, target):
        C = self.num_classes
        x = x.contiguous()
        B, _, H, W = x.shape
        N = H * W
        numel = B * C * N
        device = x.device
        gelu = torch.empty_like(x)

        BLOCK_G = 1024
        grid_g = (triton.cdiv(numel, BLOCK_G),)
        _gelu_kernel[grid_g](x, gelu, numel, BLOCK=BLOCK_G, num_warps=4)

        loss = torch.empty(B * N, device=device, dtype=x.dtype)
        grid_ce = (B * N,)
        _cross_entropy_kernel[grid_ce](gelu, target, loss, C, N, BLOCK=32, num_warps=4)

        return loss.mean()
