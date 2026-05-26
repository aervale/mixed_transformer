from dataclasses import dataclass

@dataclass
class GPTConfig:
  d_model:    int = 256
  pdrop:      float = 0.2
  block_size: int = 64
  layers:     int = 6
  heads:      int = 8
  head_dim:   int = 32
  d_ff:       int = 1024
  batch_size: int = 16

  trials:     int=100
  steps_per_trial:int=1000
  total_steps:int=100000 #trials * steps_per_trial

  wu_steps:   int=1000 # 1% of total steps
