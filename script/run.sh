python training_tokenizer.py --tokenization_strategy Char --save_file './models/model_tokenization_Char.pth' #> ./text/token_Char.txt
python training_tokenizer.py --tokenization_strategy BPE --save_file './models/model_tokenization_BPE.pth' #> ./text/token_BPE.txt
python training_tokenizer.py --tokenization_strategy GPT2 --save_file './models/model_tokenization_GPT2.pth' #> ./text/token_GPT2.txt
python training_tokenizer.py --block_size 1024 --save_file './models/model_block_size_1024.pth' #> ./text/model_block_size_1024.txt
python training_tokenizer.py --block_size 512 --save_file './models/model_block_size_512.pth' #> ./text/model_block_size_512.txt
python training_tokenizer.py --block_size 256 --save_file './models/model_block_size_256.pth' #> ./text/model_block_size_256.txt
python training_tokenizer.py --block_size 128 --save_file './models/model_block_size_128.pth' #> ./text/model_block_size_128.txt