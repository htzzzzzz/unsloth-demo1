使用 DeepSeek-R1-Distill-Llama-8B 模型 和 medical-o1-reasoning-SFT 数据集 进行训练。
在modalscope网站上下载模型，首先执行命令pip install modelscope下载 modelscope 工具，然后执行modelscope download --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B命令
对于DeepSeek-R1这种推理模型，在训练时使用COT数据集（带有思维过程的数据集）进行训练。这里使用从modelscope上下载的medical-o1-reasoning-SFT数据集
