from config import GPTConfig
from models import Transformer
from train import train_model
from utils import device
from data import vocab_size
from eval import test_model
import torch

config = GPTConfig()

model = Transformer(config.d_model, config.pdrop, config.block_size, config.d_ff, config.heads, config.layers, vocab_size).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr = 3e-4)

for i in range(10):
  train_model(model, 1000, optimizer)
  print(test_model(model, "hp", 10), test_model(model, "wiki", 10), test_model(model, "git", 10))
