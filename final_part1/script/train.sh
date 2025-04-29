# Tokenizer
python training_tokenizer.py --tokenization_strategy Char   --save_file './models/model_tokenization_Char.pth' 
python training_tokenizer.py --tokenization_strategy BPE    --save_file './models/model_tokenization_BPE.pth' 
python training_tokenizer.py --tokenization_strategy GPT2   --save_file './models/model_tokenization_GPT2.pth'
#########################################################################################################################

# Optimizer and learing rate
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
#########################################################################################################################

# Dropout and Model Size
# - 6/6
python training_tokenizer.py --dropout 0.0                  --save_file './models/model_dropout_0.pth' 
python training_tokenizer.py --dropout 0.3                  --save_file './models/model_dropout_03.pth'
python training_tokenizer.py --dropout 0.5                  --save_file './models/model_dropout_05.pth'
python training_tokenizer.py --dropout 0.7                  --save_file './models/model_dropout_07.pth'

# - 12/12
python training_tokenizer.py --n_heads 12    --n_layer 12  --dropout 0.0   --save_file './models/model_12_dropout_0.pth'
python training_tokenizer.py --n_heads 12    --n_layer 12  --dropout 0.3   --save_file './models/model_12_dropout_03.pth' 
python training_tokenizer.py --n_heads 12    --n_layer 12  --dropout 0.5   --save_file './models/model_12_dropout_05.pth' 
python training_tokenizer.py --n_heads 12    --n_layer 12  --dropout 0.7   --save_file './models/model_12_dropout_07.pth' 
