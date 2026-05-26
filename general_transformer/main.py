from config import GPTConfig
from models import Transformer
from train import train_model
from utils import device
from data import vocab_size, datasets, data_losses
from eval import test_model
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR

from checkpoint_manager import save_checkpoint, load_checkpoint
import torch

config = GPTConfig() #create a default configuration
best_ave_loss = float('inf')

model = Transformer(config.d_model, config.pdrop, config.block_size, config.d_ff, config.heads, config.layers, vocab_size).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr = 1e-4)
lin_sched = LinearLR(optimizer, 0.01, 1.0, config.wu_steps)
cos_sched = CosineAnnealingLR(optimizer, config.total_steps-config.wu_steps, 3e-5)

scheduler = SequentialLR(optimizer, schedulers = [lin_sched, cos_sched], milestones=[config.wu_steps])

best_ave_loss = load_checkpoint("checkpoints/checkpt.pt", model, optimizer, scheduler, map_location="cpu")
best_tr_loss = float("inf")
print(f'best ave loss is {best_ave_loss}')
# best_ave_loss = float("inf")

for i in range(config.trials):
  cur_loss = train_model(model, config.steps_per_trial, scheduler, optimizer)
  
  for dataset in datasets:
    set_loss = test_model(model, dataset, 100)
    data_losses[dataset].append(set_loss) #create a list of the losses for each source

  ave_loss = sum([v[-1] for v in data_losses.values()]) / len(data_losses) #take the average of the loss from each source
  print(f'trial {i}, trloss: {cur_loss} hploss: {data_losses["hp"][-1]}, ssloss: {data_losses["ss"][-1]}')
  if cur_loss < best_tr_loss:
    best_tr_loss = cur_loss
    print(f'new best training loss of {cur_loss}')
    save_checkpoint('checkpoints/checkpt2.pt', model, optimizer, scheduler, best_ave_loss, config)
  if ave_loss < best_ave_loss:
    best_ave_loss = ave_loss
    print(f'new best ave loss of {ave_loss}')
    save_checkpoint('checkpoints/checkpt.pt', model, optimizer, scheduler, best_ave_loss, config)