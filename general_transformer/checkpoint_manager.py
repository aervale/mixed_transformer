import torch

def save_checkpoint(file_name, model, optimizer, best_ave_loss):
  checkpoint = {
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "best_ave_loss": best_ave_loss
  }
  torch.save(checkpoint, file_name)

def load_checkpoint(file_name, model, optimizer, map_location):
  checkpoint = torch.load(file_name, map_location=map_location)
  model.load_state_dict(checkpoint["model_state_dict"])
  optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
  best_ave_loss = checkpoint["best_ave_loss"]