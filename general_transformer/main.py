from config import GPTConfig
from models import Transformer
from train import train_model
from utils import device
from data import vocab_size
from eval import test_model

from checkpoint_manager import save_checkpoint, load_checkpoint
import torch

config = GPTConfig()
best_ave_loss = float('inf')
hp_lossi, ss_lossi, wiki_lossi = [], [], []

model = Transformer(config.d_model, config.pdrop, config.block_size, config.d_ff, config.heads, config.layers, vocab_size).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr = 3e-4)

# load_checkpoint("../checkpoints/checkpt.pt", model, optimizer, map_location="cpu")

for i in range(100):
  train_model(model, 1000, optimizer)
  
  hp_loss = test_model(model, "hp", 10)
  hp_lossi.append(hp_loss)
  wiki_loss = test_model(model, "wiki", 10)
  wiki_lossi.append(wiki_loss)
  ss_loss = test_model(model, "ss", 10)
  ss_lossi.append(ss_loss)
  ave_loss = sum([hp_loss, wiki_loss, ss_loss]) / 3
  print(f'trial {i}, hploss: {hp_loss}, wikiloss: {wiki_loss}, ssloss: {ss_loss}')
  if ave_loss < best_ave_loss:
    best_ave_loss = ave_loss
    print(f'new best ave loss of {ave_loss}')
    save_checkpoint('checkpoints/checkpt.pt', model, optimizer, best_ave_loss)
