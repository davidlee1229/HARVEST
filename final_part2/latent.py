import torch
import torch.nn as nn
from torch.nn import functional as F
from model_2 import GPTLanguageModel
import argparse
import string
from utils_2 import get_stats, merge, encode_text_token_basic
import tiktoken
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import numpy as np
import os
import random

def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_option():
    parser = argparse.ArgumentParser('argument for embedding visualization')
    parser.add_argument('--block_size', type=int, default=256)
    parser.add_argument('--target_vocab_size', type=int, default=400)
    parser.add_argument('--tokenization_strategy', type=str, default='GPT2')
    parser.add_argument('--training_file', type=str, default='./train_data/shakespeare.txt')
    parser.add_argument('--training_file_tokenizer', type=str, default='./train_data/shakespeare.txt')
    parser.add_argument('--n_heads', type=int, default=6)
    parser.add_argument('--n_layer', type=int, default=6)
    parser.add_argument('--n_embd', type=int, default=384)
    parser.add_argument('--dropout', type=float, default=0.0)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--ckpt', type=str, default='')  # pretrained checkpoint (optional)
    parser.add_argument('--name', type=str, default='default')
    return parser.parse_args()


@torch.no_grad()
def main():
    print("#"*100)
    opt = parse_option()
    set_seed(42)
    device = opt.device
    print("load training file..", end=" ")
    with open(opt.training_file, 'r', encoding='utf-8') as f:
        text = f.read()
    with open(opt.training_file_tokenizer, 'r', encoding='utf-8') as f:
        text_token = f.read()
    print("done")

    # Tokenization
    if opt.tokenization_strategy == 'Char':
        ascii = string.printable
        chars = list(ascii)
        stoi = {ch: i for i, ch in enumerate(chars)}
        encode = lambda s: [stoi[c] for c in s]
        data = torch.tensor(encode(text), dtype=torch.long)
        vocab_size = len(chars)
    elif opt.tokenization_strategy == 'BPE':
        tokens = text_token.encode('utf-8')
        desired_vocab_size = opt.target_vocab_size
        num_merges = desired_vocab_size - 256
        ids = list(tokens)
        merges = {}
        for i in range(num_merges):
            stats = get_stats(ids)
            pair = max(stats, key=stats.get)
            idx = 256 + i
            ids = merge(ids, pair, idx)
            merges[pair] = idx
        vocab_size = desired_vocab_size
        data = torch.tensor(encode_text_token_basic(text_token, merges), dtype=torch.long)
    elif opt.tokenization_strategy == 'GPT2':
        enc = tiktoken.get_encoding('gpt2')
        data = torch.tensor(enc.encode(text), dtype=torch.long)
        vocab_size = 50257
    else:
        raise ValueError("Invalid tokenization strategy")

    print("load model..", end=" ")
    model = GPTLanguageModel(vocab_size, opt.n_embd, opt.n_heads, opt.block_size, opt.dropout, device, opt.n_layer)
    if opt.ckpt:
        model.load_state_dict(torch.load(opt.ckpt))
    model = model.to(device)
    model.eval()
    print("done")
    print(f"collect embeddings...{opt.name}")

    block_size = opt.block_size
    batch_size = 64  # you can increase this depending on GPU memory
    total_len = (len(data) // block_size) * block_size
    data = data[:total_len].view(-1, block_size)  # (N, block_size)

    embeddings = []
    for i in range(0, data.size(0), batch_size):
        xb = data[i:i + batch_size].to(device)  # (B, T)
        tok_emb = model.token_embedding_table(xb)
        pos_emb = model.position_embedding_table(torch.arange(block_size, device=device))
        x = tok_emb + pos_emb
        x = model.sa_head(x)
        x = model.blocks(x)  # (B, T, C)

        # 1) last token
        rep = x[:, -1, :]  # (B, C)

        # 2) seq mean
        # rep = x.mean(dim=1)

        embeddings.append(rep.cpu())

    all_embeddings = torch.cat(embeddings, dim=0).numpy()  # (N, C)

#     print("project to 2D using t-SNE...")
#     tsne = TSNE(n_components=2, perplexity=30, learning_rate=200, init='pca')
#     z = tsne.fit_transform(all_embeddings)

#     print("plotting...")
#     plt.figure(figsize=(10, 8))
#     plt.scatter(z[:, 0], z[:, 1], alpha=0.6, s=10)
#     plt.title("t-SNE of Transformer Block Output Representations")
#     plt.xlabel("Dim 1")
#     plt.ylabel("Dim 2")
#     plt.tight_layout()
#     # plt.show()
#     plt.savefig("tsne_output_bias_tuned.png", dpi=300)
#     plt.close()


    # os.makedirs("./2d_plot/last/500/", exist_ok=True)
    # np.save("./2d_plot/merged_all_text.npy", all_embeddings)
    # np.save("./2d_plot/shakespeare.npy", all_embeddings)
    # np.save("./2d_plot/100_bias_Attributes_Structure_Entropy.npy", all_embeddings)
    # np.save("./2d_plot/last/10/bias_all_embeddings_PCA.npy", all_embeddings)
    np.save(opt.name,all_embeddings)


if __name__ == '__main__':
    main()