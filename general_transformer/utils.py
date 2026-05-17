import torch
from config import GPTConfig
import random

config = GPTConfig()
if torch.cuda.is_available():
  device = torch.device('cuda')
elif torch.backends.mps.is_available():
  device = torch.device('mps')
else:
  device = torch.device('cpu')

def get_batch(dataset, batch_size=config.batch_size):
  x, y = [], []
  for _ in range(batch_size):
    idx = random.randint(0, len(dataset)-1)
    data = dataset[idx]
    x.append(data[:-1])
    y.append(data[1:])
  x = torch.tensor(x).to(device)
  y = torch.tensor(y).to(device)
  return x, y

def get_epoch(dataset, batch_size=config.batch_size): #extremely mps-consuming
  x, y = [], []

  indices = list(range(len(dataset)))
  random.shuffle(indices)
  for idx in range(0, len(indices), batch_size):
    batch_idx = indices[idx:idx+batch_size]
    for i in batch_idx: #gets a random index, now we get xs and ys from that index of dataset
      data = dataset[i]
      x.append(data[:-1])
      y.append(data[1:])
    yield torch.tensor(x).to(device), torch.tensor(y).to(device)