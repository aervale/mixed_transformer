from data import *
from utils import get_batch

def train_model(model, num_iters, optimizer):
  lossi = []
  for _ in range(num_iters):
    x, y = get_batch(train_blocks)
    loss, logits = model(x, y)
    lossi.append(loss)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
  return lossi