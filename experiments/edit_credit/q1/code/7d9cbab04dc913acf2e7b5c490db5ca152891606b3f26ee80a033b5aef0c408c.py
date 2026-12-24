import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_loss_kernel(y_pred, y_true, out, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for i in range(pid, tl.cdiv(numel, BLOCK), num_progs):
        idx = i * BLOCK
        mask = idx < numel
        a = tl.load(y_pred + idx, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(y_true + idx, mask=mask, other=0.0).to(tl.float32)
        d = a - b
        acc += d * d
    tl.atomic_add(out, tl.sum(acc, axis=0) / numel)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        numel = y_pred.numel()
        out = torch.zeros(1, dtype=torch.float32, device=y_pred.device)
        BLOCK = 1024
        grid = (256,)
        _mse_loss_kernel[grid](y_pred, y_true, out, numel, BLOCK=BLOCK)
        loss = out[0]
        return torch.log(loss + 1e-8)
