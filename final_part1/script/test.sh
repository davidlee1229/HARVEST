# Tokenizer

python testing_tokenizer.py --tokenization_strategy Char --ckpt './models/model_tokenization_Char.pth'
python testing_tokenizer.py --tokenization_strategy BPE --ckpt './models/model_tokenization_BPE.pth'
python testing_tokenizer.py --tokenization_strategy GPT2 --ckpt './models/model_tokenization_GPT2.pth'

#########################################################################################################################
# Optimaer and Learning rate

python testing_tokenizer.py --ckpt './models/model_optimizer_AdamW.pth'
python testing_tokenizer.py --ckpt './models/model_optimizer_SGD.pth'

python testing_tokenizer.py --ckpt './models/model_learning_AdamW_r_3e-3.pth'
python testing_tokenizer.py --ckpt './models/model_learning_AdamW_r_3e-4.pth' 
python testing_tokenizer.py --ckpt './models/model_learning_AdamW_r_3e-5.pth' 
python testing_tokenizer.py --ckpt './models/model_learning_AdamW_r_3e-6.pth'

python testing_tokenizer.py --ckpt './models/model_learning_SGD_r_3e-3.pth'
python testing_tokenizer.py --ckpt './models/model_learning_SGD_r_3e-4.pth' 
python testing_tokenizer.py --ckpt './models/model_learning_SGD_r_3e-5.pth' 
python testing_tokenizer.py --ckpt './models/model_learning_SGD_r_3e-6.pth'

#########################################################################################################################
# Dropout

python testing_tokenizer.py --ckpt './models/model_dropout_0.pth' 
python testing_tokenizer.py --ckpt './models/model_dropout_03.pth' 
python testing_tokenizer.py --ckpt './models/model_dropout_05.pth'
python testing_tokenizer.py --ckpt './models/model_dropout_07.pth'

python testing_tokenizer.py --n_heads 12    --n_layer 12  --ckpt './models/model_12_dropout_0.pth' 
python testing_tokenizer.py --n_heads 12    --n_layer 12  --ckpt './models/model_12_dropout_03.pth' 
python testing_tokenizer.py --n_heads 12    --n_layer 12  --ckpt './models/model_12_dropout_05.pth'
python testing_tokenizer.py --n_heads 12    --n_layer 12  --ckpt './models/model_12_dropout_07.pth'

#########################################################################################################################