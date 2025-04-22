# python training_tokenizer.py --learning_rate 3e-4 --save_file './models/model_learning_r_3e-4.pth' #> ./text/model_learning_rate_3e-4.txt
# python training_tokenizer.py --learning_rate 3e-3 --save_file './models/model_learning_r_3e-3.pth' #> ./text/model_learning_rate_3e-3.txt
# python training_tokenizer.py --learning_rate 3e-2 --save_file './models/model_learning_r_3e-2.pth' #> ./text/model_learning_rate_3e-2.txt
# python training_tokenizer.py --learning_rate 3e-1 --save_file './models/model_learning_r_3e-1.pth' #> ./text/model_learning_rate_3e-1.txt
python training_tokenizer.py --learning_rate 1 --save_file './models/model_learning_r_1.pth' #> ./text/model_learning_rate_1.txt
python training_tokenizer.py --optimizer SGD --save_file './models/model_optimizer_SGD.pth' #> ./text/model_optimizer_SGD.txt
python training_tokenizer.py --optimizer Adam --save_file './models/model_optimizer_Adam.pth' #> ./text/model_optimizer_Adam.txt