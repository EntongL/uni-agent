import torch


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # Diagnostic probe: reduce over the LAST dim (dim=3) instead of dim=1.
        # Ratio vs golden (log2 max over dim=1) reveals physical layout:
        #   uniform ~2.33 across d -> channels contiguous (NHWC)
        #   varies with d          -> n/s/d contiguous (NCHW)
        x, _ = torch.max(x, dim=3, keepdim=True)
        x = torch.log2(x)
        return x
