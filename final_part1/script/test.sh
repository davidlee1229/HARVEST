# python testing_tokenizer.py --tokenization_strategy Char --ckpt './models/model_tokenization_Char.pth'
# python testing_tokenizer.py --tokenization_strategy BPE --ckpt './models/model_tokenization_BPE.pth'
# python testing_tokenizer.py --tokenization_strategy GPT2 --ckpt './models/model_tokenization_GPT2.pth'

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

# python testing_tokenizer.py --ckpt './models/model_dropout_0.pth'
# python testing_tokenizer.py --ckpt './models/model_dropout_01.pth' 
# python testing_tokenizer.py --ckpt './models/model_dropout_02.pth' 
# python testing_tokenizer.py --ckpt './models/model_dropout_03.pth' 
# python testing_tokenizer.py --ckpt './models/model_dropout_04.pth'

#########################################################################################################################

# python testing_tokenizer.py --ckpt './models/model_momentum_09.pth'
# python testing_tokenizer.py --ckpt './models/model_momentum_04.pth'
# python testing_tokenizer.py --ckpt './models/model_momentum_02.pth'
# python testing_tokenizer.py --ckpt './models/model_momentum_0.pth' 

# python testing_tokenizer.py --n_heads 6 --n_layer 6 --ckpt './models/model_n_heads_6_n_layer_6.pth' 
# python testing_tokenizer.py --n_heads 3 --n_layer 6 --ckpt './models/model_n_heads_3_n_layer_6.pth' 
# python testing_tokenizer.py --n_heads 6 --n_layer 3 --ckpt './models/model_n_heads_6_n_layer_3.pth' 
# python testing_tokenizer.py --n_heads 3 --n_layer 3 --ckpt './models/model_n_heads_3_n_layer_3.pth' 

# python testing_tokenizer.py --n_embd 384 --ckpt './models/model_n_embd_384.pth' 
# python testing_tokenizer.py --n_embd 192 --ckpt './models/model_n_embd_192.pth' 

# python testing_tokenizer.py --ckpt './models/model_weight_decay_1e-4.pth'
# python testing_tokenizer.py --ckpt './models/model_weight_decay_1e-3.pth'
# python testing_tokenizer.py --ckpt './models/model_weight_decay_1e-2.pth'
# python testing_tokenizer.py --ckpt './models/model_weight_decay_1e-1.pth'












# python testing_tokenizer.py --ckpt './models/model_learning_r_3e-4.pth_SGD'
# python testing_tokenizer.py --ckpt './models/model_learning_r_3e-3.pth_SGD'
# python testing_tokenizer.py --ckpt './models/model_learning_r_3e-5.pth_SGD'
# python testing_tokenizer.py --ckpt './models/model_learning_r_3e-6.pth_SGD'


# python testing_tokenizer.py --ckpt './models/model_learning_r_3e-4_adam.pth'
# python testing_tokenizer.py --ckpt './models/model_learning_r_3e-3_adam.pth'
# python testing_tokenizer.py --ckpt './models/model_learning_r_3e-5_adam.pth'
# python testing_tokenizer.py --ckpt './models/model_learning_r_3e-6_adam.pth'