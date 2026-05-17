from datasets import load_dataset
import tiktoken
from huggingface_hub import login
import os
import random
from config import GPTConfig

enc = tiktoken.get_encoding("cl100k_base")

login(token=os.getenv("HF_TOKEN"))

hp_data = load_dataset("elricwan/HarryPotter", split="train")
hp_tokens = enc.encode(hp_data[7]["content"])
hp_tok_len = len(hp_tokens)
print(f'there are {hp_tok_len} tokens in harry potters ds')

def tokenize_up_to(dataset, text_col, max_tokens):
    toks = []
    for ex in dataset:
        toks.extend(enc.encode(ex[text_col]))
        if (len(toks)>=max_tokens):
            toks = toks[:max_tokens]
            break
    return toks

git_data = load_dataset(
    "codeparrot/github-code", 
    streaming=True,
    split = "train"
).rename_column("code", "text")

wiki_data = load_dataset(
    "HuggingFaceFW/fineweb", 
    name="CC-MAIN-2024-10",
    streaming=True,
    split = "train"
)

git_tokens = tokenize_up_to(git_data, "text", hp_tok_len)
wiki_tokens = tokenize_up_to(wiki_data, "text", hp_tok_len)

def make_splits(dataset, block_size=GPTConfig.block_size, test_split = 0.1):
    batch = [dataset[i: i+block_size+1] for i in range(0, len(dataset)-block_size, block_size)]
    split_idx = int(len(batch) * (test_split))
    return batch[split_idx:], batch[:split_idx]

hp_train, hp_test = make_splits(hp_tokens)
git_train, git_test = make_splits(git_tokens)
wiki_train, wiki_test = make_splits(wiki_tokens)

train_blocks = hp_train + git_train + wiki_train
random.shuffle(train_blocks)

vocab_size = enc.n_vocab