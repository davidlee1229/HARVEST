python training_tokenizer.py --learning_rate 3e-4 --save_file './models/model_learning_r_3e-4.pth_SGD'
python training_tokenizer.py --learning_rate 3e-3 --save_file './models/model_learning_r_3e-3.pth_SGD'
python training_tokenizer.py --learning_rate 3e-5 --save_file './models/model_learning_r_3e-5.pth_SGD'
python training_tokenizer.py --learning_rate 3e-6 --save_file './models/model_learning_r_3e-6.pth_SGD'


python training_tokenizer.py --learning_rate 3e-4 --save_file './models/model_learning_r_3e-4_adam.pth'
python training_tokenizer.py --learning_rate 3e-3 --save_file './models/model_learning_r_3e-3_adam.pth'
python training_tokenizer.py --learning_rate 3e-5 --save_file './models/model_learning_r_3e-5_adam.pth'
python training_tokenizer.py --learning_rate 3e-6 --save_file './models/model_learning_r_3e-6_adam.pth'



python training_tokenizer.py --optimizer SGD --save_file './models/model_optimizer_SGD.pth'
python training_tokenizer.py --optimizer Adam --save_file './models/model_optimizer_Adam.pth'