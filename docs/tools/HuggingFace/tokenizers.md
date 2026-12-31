---
title: "tokenizers"
order: 0
updated: 2025-08-13
---

https://hugging-face.cn/docs/tokenizers/components

## 从0构建分词器

```Python
from tokenizers import Tokenizer
from tokenizers.models import BPE

tokenizer = Tokenizer(BPE(unk_token="[UNK]"))

from tokenizers.trainers import BpeTrainer
# 添加特殊token
sepcial_tokens = ["[UNK]", "[CLS]", "[SEP]", "[PAD]", "[MASK]"]
trainer = BpeTrainer(
        vocab_size=6400, # 词汇表大小
        special_tokens=special_tokens,  # 确保这三个token被包含
        show_progress=True, # 显示训练进度
        # initial_alphabet=pre_tokenizers.ByteLevel.alphabet() # 使用ByteLevel的初始字母表
        # min_frequency=2  # 可选，设置最小频率
    )

# 使用预分词器将确保没有 token 比预分词器返回的单词更大
from tokenizers.pre_tokenizers import Whitespace
tokenizer.pre_tokenizer = Whitespace() # 在空格上拆分，使用ByteLevel在空格拆分且不需要位置token

# 训练
files = tead_text_from_jsonl(data_path)
tokenizer.train(files, trainer=trainer)

# 设置解码器
# tokenizer.decoder = decoders.ByteLevel()

# 检查特殊token的索引
assert tokenizer.token_to_id("[UNK]") == 0
# model和词表保存
tokenizer.save("./tokenizer.json"))
tokenizer.model.save("../model/")

# 加载分词器
tokenizer = Tokenizer.from_file("./tokenizer.json")

# 编码
output = tokenizer.encode("Hello, y'all! How are you 😁 ?")

# 打印分词
print(output.tokens)
# ["Hello", ",", "y", "'", "all", "!", "How", "are", "you", "[UNK]", "?"]

# 打印id
print(output.ids)
# [27253, 16, 93, 11, 5097, 5, 7961, 5112, 6218, 0, 35]

# 找回原始句子中与给定 token 对应的部分
print(output.offsets[9])
# (26, 27)
sentence = "Hello, y'all! How are you 😁 ?"
sentence[26:27]
# "😁"

# 设置后处理
from tokenizers.processors import TemplateProcessing
tokenizer.post_processor = TemplateProcessing(
    single="[CLS] $A [SEP]",
    pair="[CLS] $A [SEP] $B:1 [SEP]:1",
    special_tokens=[
        ("[CLS]", tokenizer.token_to_id("[CLS]")),
        ("[SEP]", tokenizer.token_to_id("[SEP]")),
    ],
)
output = tokenizer.encode("Hello, y'all! How are you 😁 ?")
print(output.tokens)
# ["[CLS]", "Hello", ",", "y", "'", "all", "!", "How", "are", "you", "[UNK]", "?", "[SEP]"]
output = tokenizer.encode("Hello, y'all!", "How are you 😁 ?")
print(output.tokens)
# ["[CLS]", "Hello", ",", "y", "'", "all", "!", "[SEP]", "How", "are", "you", "[UNK]", "?", "[SEP]"]

# 查看句子对应id
print(output.type_ids)
# [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
# 使用 Tokenizer.save 保存您的分词器，后处理器将随之保存。

# 批处理
output = tokenizer.encode_batch(["Hello, y'all!", "How are you 😁 ?"])
# 批处理句子对
output = tokenizer.encode_batch(
    [["Hello, y'all!", "How are you 😁 ?"], ["Hello to you too!", "I'm fine, thank you!"]]
)

# 设置填充
tokenizer.enable_padding(pad_id=3, pad_token="[PAD]")
output = tokenizer.encode_batch(["Hello, y'all!", "How are you 😁 ?"])
print(output[1].tokens)
# ["[CLS]", "How", "are", "you", "[UNK]", "?", "[SEP]", "[PAD]"]
print(output[1].attention_mask)
# [1, 1, 1, 1, 1, 1, 1, 0]
```
