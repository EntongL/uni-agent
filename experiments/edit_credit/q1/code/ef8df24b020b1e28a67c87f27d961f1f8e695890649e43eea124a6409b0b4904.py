import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_log_kernel(Y_PRED, Y_TRUE, SQ_SUM, COUNT, OUT, N, EPS: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    if pid == 0:
        offs = tl.arange(0, BLOCK)
        total = tl.zeros((), dtype=Y_PRED.dtype.element_ty)
        for start in range(0, N, BLOCK):
            idx = start + offs
            mask = idx < N
            pred = tl.load(Y_PRED + idx, mask=mask, other=0.0)
            true = tl.load(Y_TRUE + idx, mask=mask, other=0.0)
            diff = pred - true
            total += tl.sum(diff * diff, axis=0)
        tl.store(SQ_SUM, total)
        count = tl.load(COUNT)
        loss = total / count
        tl.store(OUT, tl.log(loss + EPS))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.eps = 1e-8

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        n = y_pred.numel()
        sq_sum = torch.zeros(1, device=y_pred.device, dtype=y_pred.dtype)
        count = torch.tensor([n], device=y_pred.device, dtype=y_pred.dtype)
        out = torch.empty(1, device=y_pred.device, dtype=y_pred.dtype)
        BLOCK = 1024
        _mse_log_kernel[(1,)](y_pred, y_true, sq_sum, count, out, n, EPS=self.eps, BLOCK=BLOCK)
        return out[0]
