# python training_tokenizer.py --tokenization_strategy Char   --save_file './models/model_tokenization_Char.pth' 
# python training_tokenizer.py --tokenization_strategy BPE    --save_file './models/model_tokenization_BPE.pth' 
# python training_tokenizer.py --tokenization_strategy GPT2   --save_file './models/model_tokenization_GPT2.pth'

python training_tokenizer.py --optimizer AdamW              --save_file './models/model_optimizer_AdamW.pth'
python training_tokenizer.py --optimizer SGD                --save_file './models/model_optimizer_SGD.pth'

python training_tokenizer.py --learning_rate 3e-3                  --save_file './models/model_learning_AdamW_r_3e-3.pth'
python training_tokenizer.py --learning_rate 3e-4                  --save_file './models/model_learning_AdamW_r_3e-4.pth'
python training_tokenizer.py --learning_rate 3e-5                  --save_file './models/model_learning_AdamW_r_3e-5.pth'
python training_tokenizer.py --learning_rate 3e-6                  --save_file './models/model_learning_AdamW_r_3e-6.pth'

python training_tokenizer.py --optimizer SGD --learning_rate 3e-3  --save_file './models/model_learning_SGD_r_3e-3.pth'
python training_tokenizer.py --optimizer SGD --learning_rate 3e-4  --save_file './models/model_learning_SGD_r_3e-4.pth'
python training_tokenizer.py --optimizer SGD --learning_rate 3e-5  --save_file './models/model_learning_SGD_r_3e-5.pth'
python training_tokenizer.py --optimizer SGD --learning_rate 3e-6  --save_file './models/model_learning_SGD_r_3e-6.pth'

# python training_tokenizer.py --dropout 0.0                  --save_file './models/model_dropout_0.pth' 
# python training_tokenizer.py --dropout 0.1                  --save_file './models/model_dropout_01.pth'
# python training_tokenizer.py --dropout 0.2                  --save_file './models/model_dropout_02.pth'
# python training_tokenizer.py --dropout 0.3                  --save_file './models/model_dropout_03.pth'
# python training_tokenizer.py --dropout 0.4                  --save_file './models/model_dropout_04.pth'

#########################################################################################################################

# python training_tokenizer.py --momentum 0.0                 --save_file './models/model_momentum_0.pth'
# python training_tokenizer.py --momentum 0.2                 --save_file './models/model_momentum_02.pth'
# python training_tokenizer.py --momentum 0.4                 --save_file './models/model_momentum_04.pth'
# python training_tokenizer.py --momentum 0.9                 --save_file './models/model_momentum_09.pth'

# python training_tokenizer.py --n_heads 6    --n_layer 6     --save_file './models/model_n_heads_6_n_layer_6.pth' 
# python training_tokenizer.py --n_heads 3    --n_layer 6     --save_file './models/model_n_heads_3_n_layer_6.pth' 
# python training_tokenizer.py --n_heads 6    --n_layer 3     --save_file './models/model_n_heads_6_n_layer_3.pth' 
# python training_tokenizer.py --n_heads 3    --n_layer 3     --save_file './models/model_n_heads_3_n_layer_3.pth' 

# python training_tokenizer.py --n_embd 384                   --save_file './models/model_n_embd_384.pth'
# python training_tokenizer.py --n_embd 192                   --save_file './models/model_n_embd_192.pth'

# python training_tokenizer.py --weight_decay 1e-1            --save_file './models/model_weight_decay_1e-1.pth'
# python training_tokenizer.py --weight_decay 1e-2            --save_file './models/model_weight_decay_1e-2.pth'
# python training_tokenizer.py --weight_decay 1e-3            --save_file './models/model_weight_decay_1e-3.pth'
# python training_tokenizer.py --weight_decay 1e-4            --save_file './models/model_weight_decay_1e-4.pth'