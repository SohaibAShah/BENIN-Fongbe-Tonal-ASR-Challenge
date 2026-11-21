import bitsandbytes as bnb
import torch

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
m = torch.nn.Linear(10, 10).cuda()
opt = bnb.optim.AdamW8bit(m.parameters(), lr=1e-3)
x = torch.randn(2, 10).cuda()
loss = m(x).sum()
loss.backward()
opt.step()
print("bitsandbytes AdamW8bit test successful!")
