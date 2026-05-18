from data import *
from utils import get_batch
import torch

def train_model(model, num_iters, scheduler, optimizer):
  lossi = []
  for _ in range(num_iters):
    x, y = get_batch(train_blocks)
    loss, logits = model(x, y)
    lossi.append(loss)

    optimizer.zero_grad()
    loss.backward()
    
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    scheduler.step()
  return lossi