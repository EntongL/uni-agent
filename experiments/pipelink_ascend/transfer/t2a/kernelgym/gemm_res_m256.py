import torch


class Model(torch.nn.Module):
    def forward(self, a, b, residual):
        return ((a.float() @ b.float()) + residual.float()).half()


def get_inputs():
    return [torch.randn(256, 2048, dtype=torch.float16),
            torch.randn(2048, 2048, dtype=torch.float16),
            torch.randn(256, 2048, dtype=torch.float16)]


def get_init_inputs():
    return []
