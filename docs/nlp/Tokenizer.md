---
title: "Tokenizer"
order: 0
updated: 2026-03-02
---

[ref]:http://xhslink.com/m/dum0EqwW1T 

## BPE, Byte-Pair Encoding

### 原理


**算法步骤**
1. 初始化：将所有字符作为初始词汇表中的单元
2. 统计频次：对文本进行统计，记录每个字符或字符组合的频次
3. 合并：在每次迭代中，选择频次最高的字符或字符组合，将其合并为一个新的单元，并将其作为新的词汇表中的单元
4. 更新词汇表：更新词汇表，将新合并的单元添加到词汇表中
5. 重复步骤2 和 3，直到达到预设的词汇表大小或满足停止条件


例：假设有一份语料，其中包含以下单词，数字表示单词出现的次数:

`faster&lt;/ w>:8, higher&lt;/ w>:6, stronger&lt;/ w>:7`

首先将其中的每个字符作为一个 token，得到的 token 如下:1

`f a s t e r&lt;/w>:8, h i g h e r&lt;/ w>:6, s t r o n g e r&lt;/ w>:7`

对应的字典如下:

`'a','e','f','g','h','i','n','o','r','s','t','r&lt;/ w>'`

统计每两个 token 相邻出现的次数，得到如下结果:

`'fa':8, 'as':8, 'st':15, 'te':8,'er&lt;/ w>':21, "hi':6, 'ig':6, 'gh':6, 'he':6, 'tr':7, 'ro':7, 'on':7, 'ng':7, 'ge':7`

将出现次数最多的字符`e`和 `r&lt;/ w>`对合并` er&lt;/w>`，这也是 Byte Pair 字节对的名称由来，token变为:

`f a s t er&lt;/ w>:8, h i g h er&lt;/ w>:6, s t r o n g er&lt;/ w>:7`

更新字典，对应的字典变化为:

`'a','f','g','h','i','n','o','s','r','t','er&lt;/ w>'`

> 注：此时的`e`和`r&lt;/ w>`都被`er`消融了，因为在这些 token 中除了`er`中有`e`和` r&lt;/ w>`，其他地方都没有`e`和 `r&lt;/ w>`了。

重复第二步，现在`er&lt;/ w>`已经是一个 token 了，继续统计相邻 token 出现的次数，得到如下结果:5.

`'fa':8, 'as':8, 'st':15, 'ter&lt;/ w>':8, 'hi':6, 'ig':6, 'gh':6, 'her&lt;/ w>':6, 'tr':7, 'ro':7, 'on':7, 'ng':7, 'ger&lt;/W>':7`

将出现次数最多的字符`s`和`t`对合并 `st`，token 变为:

`fa st er&lt;/ w>:8, high er&lt;/ w>:6, st rong er&lt;/ w>:7`

重复上述步骤直到达到预设的token数量或者达到预设的迭代次数

### 代码

```Python
from collections import Counter, defaultdict

class BPE:
    def __init__(self, num_merges):
        self.num_merges = num_merges
        self.merges = {}          # {(pair): new_token}
        self.vocab = set()        # 最终的子词词汇表
        self._special_tokens = [] # 可扩展：如 [UNK], [CLS] 等

    def get_stats(self, word_freqs):
        """统计相邻符号对的频率"""
        pairs = defaultdict(int)
        for word, freq in word_freqs.items():
            symbols = word.split()  # 如 ['l', 'o', 'w', '</w>']
            for i in range(len(symbols) - 1):
                pair = (symbols[i], symbols[i+1])
                pairs[pair] += freq
        return pairs

    def merge_vocab(self, pair, word_freqs):
        """将 vocab 中的所有词里的 (a,b) 对合并为 ab"""
        bigram = ' '.join(pair)      # 要替换的两个符号：'a b'
        replacement = ''.join(pair)  # 替换后的符号：'ab'
        new_word_freqs = {}

        for word, freq in word_freqs.items():
            # 将 'a b c' -> 'ab c'，只替换连续的 a b
            new_word = word.replace(bigram, replacement)
            new_word_freqs[new_word] = freq

        return new_word_freqs

    def add_end_of_word(self, words):
        """为每个词添加结束标记 </w>"""
        return [word + ' </w>' for word in words]

    def fit(self, corpus):
        """训练 BPE 模型"""
        # 分词并统计频率
        words = corpus.strip().split()
        word_freqs = Counter(words)
        
        # 添加结束符，并将每个字符拆开：'low' -> 'l o w </w>'
        split_words = [' '.join(list(word)) + ' </w>' for word in words]
        word_freqs = {sw: word_freqs[orig] for sw, orig in zip(split_words, words)}

        print("Initial word representations:")
        for w, f in word_freqs.items():
            print(f"  {w} : {f}")

        # 开始合并
        for i in range(self.num_merges):
            pairs = self.get_stats(word_freqs)
            if not pairs:
                break
            best_pair = max(pairs, key=pairs.get)
            freq = pairs[best_pair]
            print(f"\nMerge {i+1}: {best_pair} -> {''.join(best_pair)} (freq={freq})")

            # 记录合并规则
            self.merges[best_pair] = ''.join(best_pair)

            # 执行合并
            word_freqs = self.merge_vocab(best_pair, word_freqs)

            print("Current vocab:")
            for w, f in word_freqs.items():
                print(f"  {w} : {f}")

        # 构建最终词汇表：所有可能出现的子词单元
        self.vocab = set()
        for word in word_freqs.keys():
            tokens = word.split()
            self.vocab.update(tokens)
        # 添加原始字符
        all_chars = set(''.join(words)) | {'</w>'}
        self.vocab.update(all_chars)

        print(f"\nFinal Vocabulary ({len(self.vocab)} items):", sorted(self.vocab))
        print("Merges:", {f"{k[0]}+{k[1]}": v for k, v in self.merges.items()})

    def encode(self, text):
        """将输入文本编码为子词单元列表"""
        words = text.strip().split()
        encoded = []

        for word in words:
            # 转换为带 </w> 的符号序列
            symbols = list(word) + ['</w>']
            word_with_spaces = ' '.join(symbols)

            # 应用所有合并规则
            for pair, merged in self.merges.items():
                a, b = pair
                ab = a + b
                # 替换格式：'a b' -> 'ab'
                word_with_spaces = word_with_spaces.replace(f'{a} {b}', ab)

            # 得到子词列表
            subwords = word_with_spaces.split()
            encoded.append(subwords)

        return encoded

    def decode(self, tokens):
        """简单解码：移除 </w> 并拼接"""
        words = []
        for seq in tokens:
            joined = ''.join(seq)
            word = joined.replace('</w>', '')
            words.append(word)
        return words
    
# 示例语料
corpus = "low lower lowest new newer newest"

# 训练 BPE，进行 10 次合并
bpe = BPE(num_merges=10)
bpe.fit(corpus)

# 编码新词
print("\nEncoded 'newer':", bpe.encode("newer lower"))
print("Decoded:", bpe.decode(bpe.encode("newer lower")))
```


**优点**
BPE 是一种无监督学习算法，不需要人工标注的分词数据即可进行词汇划
<strong>适应性强：</strong>BPE 可以根据语料库进行自适应，能够学习到不同语种、领域的词汇特点，适用范围广。
<strong>有效处理未登录词：</strong>BPE 可以将未登录词分割成较小的子词，从而提高模型对未登录词的处理能力。


**缺点**
BPE 词汇表大小固定，如果遇到未登录词，分割为子词会增加语义上的困影
<strong>等分割问题：</strong>BPE 算法在合并时选择频次最高的字符或字符组合，导致某些词被粗糙地分割，产生半词或半短语。
<strong>分词效率较低：</strong>BPE算法是一个迭代的过程，可能需要大量的计算资源和时间来处理大规模的文本数据。


## WordPiece

https://zhuanlan.zhihu.com/p/664717335


**算法步骤**
1. 初始化词汇表:

   - 将训练语料中的每个单词拆分为字符序列。
   - 初始化词汇表为所有唯一的字符，以及一些特殊标记(如`[PAD]`，`[UNK]`，`[CLS]`等)。
2. 计算概率得分:

   - 对于每个可能的子词扩展(如`ab`扩展为`abc`)，计算其加入词汇表后的概率得分。
   - 得分公式为:
$score(A,B)=\frac{freq(AB)}{freq(A)\times freq(B)}$

其中，$freq(AB)$是子词AB的频率，$freq(A)$和$freq(B)$分别是子词A和B的频率。通过对比频值的对数进行分词
1. 选择最优子词扩展:

   - 找出得分最高的子词扩展，并将其加入词汇表。
2. 迭代扩展:

   - 重复步骤2和3，直到达到指定的词汇表大小或无法再扩展为止。


WordPiece不只看$A$和$B$出现的次数，而是看合并后的$AB$在语料库中出现的概率，是否显著高于$A$和$B$独立出现的概率。

优势：语义聚合能力强，比起 BPE，它更能保留具有完整语义的子词。它会优先合并那些“非你不可”的组合。

## Unigram
