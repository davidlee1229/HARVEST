import torch
import torch.nn as nn
from torch.nn import functional as F
from model_1 import GPTLanguageModel
import argparse
import string
from utils_1 import get_batch, estimate_loss, levenshtein_distance, get_stats,merge,decode_token_basic,encode_text_token_basic
import tiktoken
import numpy as np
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
    parser = argparse.ArgumentParser('argument for training')

    parser.add_argument('--max_iters'              ,    type=int  ,   default=1024,   help='Max Iterations of the Training Process'   )
    parser.add_argument('--block_size'             ,    type=int  ,   default=256 ,   help='Size of blocks to process vocabulary'     )
    parser.add_argument('--batch_size'             ,    type=int  ,   default=256 ,   help='batch_size'                               )
    parser.add_argument('--eval_iters'             ,    type=int  ,   default=30  ,   help='Eval Iterations of the Training Process'  )
    parser.add_argument('--eval_interval'          ,    type=int  ,   default=30  ,   help='Max Iterations of the Training Process'   )
    parser.add_argument('--target_vocab_size'      ,    type=int  ,   default=500 ,   help='target vocab size'                        )
    parser.add_argument('--learning_rate'          ,    type=float,   default=3e-4,   help='learning rate'           )
    parser.add_argument('--dropout'                ,    type=float,   default=0.2 ,   help='dropout'                 )
    parser.add_argument('--momentum'               ,    type=float,   default=0.9 ,   help='momentum'                )
    parser.add_argument('--weight_decay'           ,    type=float,   default=1e-2,   help='weight_decay 1e-4 ~ 1e-1')
            
    # model dataset
    parser.add_argument('--n_heads'                ,    type=int  ,   default=6            ,  help='Number of Heads in Attention Block' )
    parser.add_argument('--n_layer'                ,    type=int  ,   default=6            ,  help='Number of Layers in Attention Block')
    parser.add_argument('--n_embd'                 ,    type=int  ,   default=384          ,  help='Embedding dimension'                )
    parser.add_argument('--model'                  ,    type=str  ,   default='basic'                                                   )
    parser.add_argument('--loss'                   ,    type=str  ,   default='NLL'                                                     )
    parser.add_argument('--tokenization_strategy'  ,    type=str  ,   default='GPT2'                                                    )
    parser.add_argument('--optimizer'              ,    type=str  ,   default='AdamW'      ,  choices=['SGD', 'AdamW']                  )
    parser.add_argument('--training_file_tokenizer',    type=str  ,   default='./train_data/shakespeare.txt'                            )
    parser.add_argument('--training_file'          ,    type=str  ,   default='./train_data/shakespeare.txt'                            )
    parser.add_argument('--save_file'              ,    type=str  ,   default='./models/test_tokenizer.pth'                             )
    parser.add_argument('--dataset'                ,    type=str  ,   default='shakespeare',  choices=['shakespeare'], help='dataset'   )
    parser.add_argument('--device'                 ,    type=str  ,   default='cuda:0'                                                  )
    parser.add_argument('--ckpt'                   ,    type=str  ,   default=''                                                        )

    opt = parser.parse_args()
    
    # Print only options that differ from defaults
    default_opt = parser.parse_args([])  # Parses with default args
    print("Options that differ from default:")
    for key, value in vars(opt).items():
        if getattr(default_opt, key) != value:
            print(f"  {key}: {value}")

    return opt


def main():
    print("#"*100)
    opt = parse_option()
    print("-"*100) 
    set_seed(42)
    print("load training file..", end=" ")
    with open(opt.training_file, 'r', encoding='utf-8') as f:
        text = f.read()
    with open(opt.training_file_tokenizer, 'r', encoding='utf-8') as f:
        text_token = f.read()
    print("done")
    
    
    
    print("training tokenizer..", end=" ")
    if(opt.tokenization_strategy == 'Char'):
        ascii = string.printable
        chars = list(ascii)
        vocab_size = len(chars)
        stoi = {ch: i for i, ch in enumerate(chars)}
        itos = {i: ch for i, ch in enumerate(chars)}
        encode = lambda s: [stoi[c] for c in s]
        decode = lambda l: ''.join([itos[i] for i in l])
        data = torch.tensor(encode(text), dtype=torch.long)

    elif(opt.tokenization_strategy == 'BPE'):
        tokens = text_token.encode('utf-8')
        desired_vocab_size = opt.target_vocab_size
        num_merges = desired_vocab_size - 256
        ids = list(tokens)

        merges = {}
        for i in range(num_merges):
            stats = get_stats(ids)
            pair  = max(stats, key=stats.get)
            idx = 256 + i
            ids = merge(ids, pair, idx)
            merges[pair] = idx

        vocab = {idx: bytes([idx]) for idx in range(256)}
        for (p0,p1), idx in merges.items():
            vocab[idx] = vocab[p0] + vocab[p1]
        vocab_size = desired_vocab_size
        data = torch.tensor(encode_text_token_basic(text_token,merges), dtype=torch.long)
    elif(opt.tokenization_strategy == 'GPT2'):
        enc = tiktoken.get_encoding('gpt2')
        vocab_size = 50257
        data = torch.tensor(enc.encode(text), dtype=torch.long)
    else:
        assert False, "no such tokenization strategy"
    print("done")   
    
    n = int(0.9 * len(data))  # first 90% will be train, rest val
    train_data = data[:n]
    val_data = data[n:]
    print("load model..", opt.model, end=" ")
    model = GPTLanguageModel(vocab_size, opt.n_embd, opt.n_heads, opt.block_size, opt.dropout, opt.device, opt.n_layer)
    # model = model.to(torch.float16)
    if(opt.ckpt != ''):
        model.load_state_dict(torch.load(opt.ckpt))
    model = model.to(opt.device)
    print("done")

    
    # create a PyTorch optimizer
    
    if opt.optimizer == 'AdamW':
        optimizer = torch.optim.AdamW(model.parameters(), lr=opt.learning_rate, weight_decay=opt.weight_decay)
    elif opt.optimizer == 'SGD':
        optimizer = torch.optim.SGD(model.parameters(), lr=opt.learning_rate, weight_decay=opt.weight_decay, momentum = opt.momentum)
    else:
        raise ValueError(f"Unknown optimizer: {opt.optimizer}")


    print("training model start")

    for iter in range(opt.max_iters):

        # every once in a while evaluate the loss on train and val sets
        if iter % 100 == 0:
            losses = estimate_loss(opt,model,train_data,val_data)
            print(f"\t step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

        # sample a batch of data
        xb, yb = get_batch('train',train_data,val_data,opt)

        # evaluate the loss
        logits, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    save_file = opt.save_file
    torch.save(model.state_dict(), save_file)
    print("training model done")

if __name__ == "__main__":
    #tokenizer_test()
    main()