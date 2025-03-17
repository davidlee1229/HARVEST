# Spring 2025 AIFirst Project Starter Code

## Project Introduction

## Directory Information

## Code Usage

1. Go to scripts/pretrain/dataset_of_choice
2. Modify the script to have the parameters of interest for your experiment.
3. Within this script, there is a field where you can specify the "method" and its "type"
4. Type can be set to HEX_fixed or HEX_adaptive to specify the manner in which localized regularization is added throughout training.
5. On the command line you can initiate training of the backbone with:
```
python3 main_pretrain.py scripts/pretrain/dataset_of_interest script.yaml
```
6. All other functionalities are the same as in the solo-learn codebase.

## Acknowledgements/Resources

This code base draws from the NLP courses taught by Andrej Karpathy. His github can be found at https://github.com/karpathy/nn-zero-to-hero.

