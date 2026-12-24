import torch
import triton
import triton.language as tl


@triton.jit
def _probe_kernel(out_ptr, C, W):
    pid = tl.program_id(0)
    col = pid % W
    bc = pid // W
    c = bc % C
    b = bc // C
    tl.store(out_ptr + pid, c.to(tl.float32))


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, stride, diagonal):
        super().__init__()
        self.stride = stride
        self.diagonal = diagonal

    def forward(self, x):
        out = torch.empty_like(x)
        C, W = x.shape[-2], x.shape[-1]
        grid = (x.numel(),)
        _probe_kernel[grid](out, C, W)
        return out
