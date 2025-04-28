import torch.nn as nn
import torch
from final_part1.model import GPTLanguageModel
import argparse
from utils import get_batch, estimate_loss, levenshtein_distance, get_stats,merge,decode_token_basic,encode_text_token_basic
from rouge import Rouge
import string
import tiktoken
import random
import numpy as np
import os
import glob
from statistics import mean


def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def parse_option():
    parser = argparse.ArgumentParser('argument for training')
    
    # Training argument
    parser.add_argument('--block_size'              ,   type=int    ,   default=256             ,   help='Size of blocks to process vocabulary' )
    parser.add_argument('--batch_size'              ,   type=int    ,   default=256             ,   help='batch_size'                           )
    parser.add_argument('--vocab_size'              ,   type=int    ,   default=500             ,   help='Size of blocks to process vocabulary' )
    parser.add_argument('--dropout'                 ,   type=float  ,   default=0.0             ,   help='dropout'                              )

    # Model Architecture argument
    parser.add_argument('--n_heads'                 ,   type=int    ,   default=6               ,   help='Number of Heads in Attention Block'   )
    parser.add_argument('--n_layer'                 ,   type=int    ,   default=6               ,   help='Number of Layers in Attention Block'  )
    parser.add_argument('--n_embd'                  ,   type=int    ,   default=384             ,   help='Embedding dimension'                  )
    parser.add_argument('--model'                   ,   type=str    ,   default='basic'                                                         )
    parser.add_argument('--loss'                    ,   type=str    ,   default='NLL'                                                           )
    parser.add_argument('--tokenization_strategy'   ,   type=str    ,   default='GPT2'                                                          )
    parser.add_argument('--generate_token_number'   ,   type=int    ,   default=100                                                             )
    parser.add_argument('--training_file'           ,   type=str    ,   default='./train_data/shakespeare.txt'                                  )
    parser.add_argument('--testing_file_prompt'     ,   type=str    ,   default='./test_data/test_prompt_1.txt'                                 )
    parser.add_argument('--testing_file_response'   ,   type=str    ,   default='./test_data/test_response_1.txt'                               )
    parser.add_argument('--testing_file_answer'     ,   type=str    ,   default='./test_data/test_answer_1.txt'                                 )
    parser.add_argument('--dataset'                 ,   type=str    ,   default='shakespeare'   ,   help='dataset', choices=['shakespeare']     )
    parser.add_argument('--device'                  ,   type=str    ,   default='cuda:0'                                                        )
    parser.add_argument('--ckpt'                    ,   type=str    ,   default='./models/test.pth'                                             )

    opt = parser.parse_args()
    
    # Print only options that differ from defaults
    default_opt = parser.parse_args([])  # Parses with default args
    print("Options that differ from default:")
    for key, value in vars(opt).items():
        if getattr(default_opt, key) != value:
            print(f"  {key}: {value}")


    return opt

def evaluate_all():
    print("-" * 100)
    set_seed(42)
    opt = parse_option()

    prompt_files = sorted(glob.glob('./test_data/test_prompt_*.txt'))
    answer_files = sorted(glob.glob('./test_data/test_answer_*.txt'))
    response_files = sorted(glob.glob('./test_data/test_response_*.txt'))

    lev_scores = []
    rouge_1 = []
    rouge_2 = []
    rouge_l = []

    if opt.tokenization_strategy == 'Char':
        ascii = string.printable
        chars = list(ascii)
        vocab_size = len(chars)
        stoi = {ch: i for i, ch in enumerate(chars)}
        itos = {i: ch for i, ch in enumerate(chars)}
        encode = lambda s: [stoi[c] for c in s]
        decode = lambda l: ''.join([itos[i] for i in l])
    elif opt.tokenization_strategy == 'GPT2':
        enc = tiktoken.get_encoding('gpt2')
    elif opt.tokenization_strategy == 'BPE':
        # Set up BPE tokenizer
        vocab_size = opt.vocab_size
        text_token = open(opt.training_file, 'r', encoding='utf-8').read()
        tokens = text_token.encode('utf-8')
        desired_vocab_size = opt.vocab_size
        num_merges = desired_vocab_size - 256
        ids = list(tokens)
        merges = {}
        for i in range(num_merges):
            stats = get_stats(ids)
            pair = max(stats, key=stats.get)
            idx = 256 + i
            ids = merge(ids, pair, idx)
            merges[pair] = idx
        vocab = {idx: bytes([idx]) for idx in range(256)}
        for (p0, p1), idx in merges.items():
            vocab[idx] = vocab[p0] + vocab[p1]

    model = GPTLanguageModel(
        vocab_size=(vocab_size if opt.tokenization_strategy != 'GPT2' else 50257),
        n_embd=opt.n_embd,
        n_head=opt.n_heads,
        block_size=opt.block_size,
        dropout=opt.dropout,
        device=opt.device,
        n_layer=opt.n_layer
    )
    model.eval()
    model = model.to(opt.device)
    model.load_state_dict(torch.load(opt.ckpt, weights_only=True))

    rouge = Rouge()

    for p_file, a_file, r_file in zip(prompt_files, answer_files, response_files):
        with open(p_file, 'r', encoding='utf-8') as f:
            prompt = f.read()
        with open(a_file, 'r', encoding='utf-8') as f:
            answer = f.read()

        if opt.tokenization_strategy == 'Char':
            context = torch.tensor(encode(prompt), device=opt.device).unsqueeze(0)
            number_gen = len(answer)
            response = decode(model.generate(context, max_new_tokens=number_gen, block_size=opt.block_size)[0].tolist())
        elif opt.tokenization_strategy == 'GPT2':
            context = torch.tensor(enc.encode(prompt), device=opt.device).unsqueeze(0)
            number_gen = len(enc.encode(answer))
            response = enc.decode(model.generate(context, max_new_tokens=number_gen, block_size=opt.block_size)[0].tolist())
        elif opt.tokenization_strategy == 'BPE':
            encoded_prompt = torch.tensor(encode_text_token_basic(prompt, merges), device=opt.device).unsqueeze(0)
            number_gen = len(encode_text_token_basic(answer, merges))
            generated = model.generate(encoded_prompt, max_new_tokens=number_gen, block_size=opt.block_size)[0].tolist()
            response = decode_token_basic(generated, vocab)

        with open(r_file, 'w') as f:
            f.write(response)

        lev = levenshtein_distance(answer, response)
        lev_scores.append(lev)

        try:
            score = rouge.get_scores(response, answer)[0]
            rouge_1.append(score['rouge-1']['f'])
            rouge_2.append(score['rouge-2']['f'])
            rouge_l.append(score['rouge-l']['f'])
        except Exception as e:
            print(f"ROUGE scoring error for {p_file}: {e}")

    print(f"\nAverage Levenshtein Distance: {mean(lev_scores):.2f}")
    print(f"Average ROUGE-1 F1: {mean(rouge_1):.4f}")
    print(f"Average ROUGE-2 F1: {mean(rouge_2):.4f}")
    print(f"Average ROUGE-L F1: {mean(rouge_l):.4f}")
    print("-" * 100)

def main():
    evaluate_all()
    print("-"*100) 

if __name__ == "__main__":

    main()

    
