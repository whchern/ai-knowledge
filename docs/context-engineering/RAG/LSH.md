---
title: "LSH"
order: 0
updated: 2026-03-04
---

## 局部敏感哈希(Locality-Sensitive Hashing，LSH)

局部敏感哈希（Locality-Sensitive Hashing，LSH）是一种用于在高维空间中快速搜索相似项的近似搜索技术。它特别适用于处理大规模数据集，其中传统的精确搜索方法可能变得过于昂贵或不可行。

LSH 的主要思想是**将相似的项映射到相同的桶（buckets）中，从而可以在相似的项之间进行快速的搜索**。它通过在数据集中构建哈希表来实现这一目的。

- **以下是 LSH 的一般工作流程：**

1. **特征提取**：将数据点表示为特征向量，这些特征可以是任意类型的，例如文本、图像或数值数据。**(例如：使用k-shingling将文本转换为稀疏向量)。**
2. **哈希函数选择**：选择一组哈希函数，这些函数将特征向量映射到哈希空间。这些哈希函数通常被设计为局部敏感的，也就是说，相似的项在哈希空间中有更高的概率被映射到相同的桶中。**（例如：通过MinHashing创建“签名”）**
3. **桶的构建**：将所有数据点通过哈希函数映射到桶中。
4. **查询**：给定一个查询项，将其通过相同的哈希函数映射到哈希空间，并查找相同桶中的项，以找到近似的邻居。
5. **候选项筛选**：对于返回的相邻项集，通过进一步的计算或筛选来确定最终的相似项。


- **常见的 LSH 变体包括：**

1. MinHash LSH：用于处理集合数据的LSH变体，通过将集合映射到MinHash签名来进行相似度搜索。
2. LSH Forest：用于高维空间中的范围搜索，可以有效地处理最近邻搜索。
3. SimHash LSH：用于处理高维二进制数据的LSH变体，通过将特征向量映射到二进制码并进行哈希操作。
4. Cosine LSH：用于处理余弦相似度的LSH变体，通常用于文本或向量空间模型中的相似性搜索。

LSH 是一种强大的技术，可以用于许多领域，包括信息检索、推荐系统、图像和音频处理等。它提供了一种有效的方法来解决大规模数据集中的相似性搜索问题。

![](/assets/context-engineering/RAG/LSH/01.png)

## 文档分片（shingling）

##### **k-Shingling：文本到shingles的转换**

**k-Shingling** 是一种将文本字符串转换为一组“shingles”（片段）的方法。这个过程类似于在文本上滑动一个长度为k的窗口，并在每一步记录下窗口内的内容。通过这种方法，可以得到文本的shingles集合。

```Python
a = "flying fish flew by the space station"
b = "we will not allow you to bring your pet armadillo along"
c = "he figured a few sticks of dynamite were easier than a fishing pole to catch fish"

def shingle(text: str, k: int=2):
    shingle_set = []
    for i in range(len(text) - k+1):
        shingle_set.append(text[i:i+k])
    return set(shingle_set)

a = shingle(a, k)
b = shingle(b, k)
c = shingle(c, k)
print(a)

# {'y ', 'pa', 'ng', 'yi', 'st', 'sp', 'ew', 'ce', 
#'th', 'sh', 'fe', 'e ', 'ta', 'fl', ' b', 'in', 'w ', 
#' s', ' t', 'he', ' f', 'ti', 'fi', 'is', 'on', 'ly',
# 'g ', 'at', 'by', 'h ', 'ac', 'io'}
```

有了的shingles后创建稀疏向量，需要将所有集合合并为一个包含所有集合中所有shingles的大集合词汇表（或vocab）。

![](/assets/context-engineering/RAG/LSH/02.png)

所有 shingle 集合合并后，创建了词汇表（vocab）。使用这个词汇表，为每个集合创建稀疏向量。具体来说，在词汇表长度上创建一个全零向量，然后检查哪些shingle出现在集合中，将相应位置的值设为 1。(One-hot)

![](/assets/context-engineering/RAG/LSH/03.png)


## MinHashing

MinHash 是一种用于近似集合相似度计算的技术。它被广泛用于大规模数据集中的快速相似度估计，特别是在处理文本、图像和网络数据等领域。

MinHash 的基本思想是**通过将集合中的元素哈希成一个较小的签名（通常是一个固定长度的整数或比特串），从而快速地比较两个集合之间的相似度。**

MinHash 算法的主要步骤如下：

1. <strong>集合转换成签名：</strong>对于一个集合中的元素，通过哈希函数将其映射到一个固定长度的哈希值。通常会使用多个哈希函数生成多个哈希值，这样就得到了一个签名。
2. <strong>选择最小值：</strong>从生成的哈希值中选取最小的一个作为该集合的MinHash值。
3. <strong>重复以上步骤：</strong>对于每个集合，重复以上两个步骤，得到所有元素的MinHash值。

MinHash 的关键优势在于它可以**以很小的内存占用和低计算成本来估计集合之间的相似度**。这对于处理大规模数据集是非常重要的。MinHash 通常与其他技术一起使用，例如 Locality-Sensitive Hashing (LSH)，以便在大型数据集中快速地找到相似的集合或项。

需要注意的是，**MinHash 是一种概率性算法，它提供的相似度估计是以一定的概率为基础的**。因此，在应用中需要根据具体情况进行适当的参数设置和结果解释。

- **实践：**

MinHashing签名是通过将稀疏向量转换为密集的数值向量来创建的。这个过程涉及到以下几个关键步骤：

1. **生成随机排列的计数向量**：首先，创建一个从1到词汇表长度的计数向量，并对其进行随机排列。这个排列的向量将用于后续的MinHashing计算。
2. **对齐稀疏向量中的1**：接着，对于稀疏向量中的每个1，需要找到与之对齐的**最小排列数字**。这个数字将作为签名中的一个值。

通过一个具体的例子来说明这个过程：

- 假设有一个较小的词汇表，包含6个值，这有助于可视化MinHashing的过程。
- 从词汇表中随机排列计数向量，例如：`[5, 1, 3, 2, 4, 6]`。
- 然后，检查稀疏向量中的每个位置，看是否存在对应的shingle。如果存在，对应的稀疏向量值为1；如果不存在，则为0。

![](/assets/context-engineering/RAG/LSH/04.png)

在这里，使用四个minhash函数/向量来创建一个四位数的签名向量。如果你在每个minhash函数中从1开始计数，并找出与稀疏向量中的1对齐的第一个值——你会得到 2412。通过这种方式，可以为稀疏向量中的每个1生成一个MinHash值。为了创建完整的MinHash签名，需要为签名中的每个位置分配一个不同的MinHash函数，并重复上述过程多次。下面用代码实现它。有三个步骤：

1. **生成一个随机化的minhash向量**

```Python
vocab = a.union(b).union(c)
hash_ex = list(range(1, len(vocab)+1))

from random import shuffle

shuffle(hash_ex)
```

1. **遍历这个随机的 MinHash 向量（从 1 开始），将每个值的索引与稀疏向量 a_1hot 中的等效值进行匹配。如果找到 1，该索引就是签名值。**

```Python
a_1hot = [1 if i in a else 0 for i in vocab]
b_1hot = [1 if i in b else 0 for i in vocab]
c_1hot = [1 if i in c else 0 for i in vocab]
print(f"7 -> {hash_ex.index(7)}")

for i in range(1, 5):
    print(f"{i} -> {hash_ex.index(i)}")
    
for i in range(1, len(vocab)+1):
    idx = hash_ex.index(i)
    signature_val = a_1hot[idx]
    print(f"{i} -> {idx} -> {signature_val}")
    if signature_val == 1:
        print('match!')
        break
```

1. **通过多次迭代构建签名**

```Python
def create_hash_func(size: int):
    # 创建哈希向量/函数
    hash_ex = list(range(1, len(vocab)+1))
    shuffle(hash_ex)
    return hash_ex

def build_minhash_func(vocab_size: int, nbits: int):
    # 创建多个minhash向量
    hashes = []
    for _ in range(nbits):
        hashes.append(create_hash_func(vocab_size))
    return hashes

# 创建20个minhash向量
minhash_func = build_minhash_func(len(vocab), 20)

def create_hash(vector: list):
    # 用于创建签名的函数
    signature = []
    for func in minhash_func:
        for i in range(1, len(vocab)+1):
            idx = func.index(i)
            signature_val = vector[idx]
            if signature_val == 1:
                signature.append(idx)
                break
    return signature

# 创建签名
b_1hot = [1 if i in b else 0 for i in vocab]
c_1hot = [1 if i in c else 0 for i in vocab]

a_sig = create_hash(a_1hot)
b_sig = create_hash(b_1hot)
c_sig = create_hash(c_1hot)

print(a_sig)
print(b_sig)
# [70, 19, 84, 88, 112, 46, 54, 75, 68, 15, 15, 85, 94, 93, 51, 29, 75, 68, 110, 108]
# [62, 14, 106, 80, 57, 114, 62, 12, 127, 39, 121, 104, 14, 23, 2, 127, 12, 33, 45, 45]
```


## 带状划分（banding）

## MinHash&LSH进行相似文本筛选和去重的例子

```Python
from datasketch import MinHash, MinHashLSH
# 创建一个 MinHash 对象
def create_minhash(data):
    minhash = MinHash(num_perm=128)  # num_perm 是哈希函数的数量，可以根据需要调整
    for d in data:
        minhash.update(d.encode('utf8'))
    return minhash
# 创建一些示例数据（中文长句子）
sentences = ["今天天气很好，阳光明媚，适合出门散步。",
            "我喜欢读书，尤其是科幻小说。",
            "这个城市的夜景非常漂亮，尤其是灯光璀璨的CBD区。",
            "我的家乡是一个美丽的小镇，四季分明，景色宜人。",
            "学习新知识让我感到充实和快乐。",
            "我喜欢健身，每天都会去健身房锻炼。",
            "这家餐厅的菜品非常美味，尤其是他们的特色菜。",
            "我喜欢旅行，尤其喜欢去一些自然风光优美的地方。",
            "听音乐是我放松心情的最爱之一。",
            "看电影是我周末最喜欢做的事情之一，我喜欢各种类型的电影。"]
# 创建 MinHash 对象并插入到 LSH 中
lsh = MinHashLSH(threshold=0.5, num_perm=128)  
# threshold 是相似度阈值，可以根据需要调整
for idx, sentence in enumerate(sentences):
    minhash = create_minhash(list(sentence))
    lsh.insert(idx, minhash)
# 查找相似的集合
query_minhash = create_minhash(list('听音乐是我放松心情的最爱'))
results = lsh.query(query_minhash)
# 输出相似度分数
for result in results:
    minhash = create_minhash(list(sentences[result]))
    jaccard_similarity = query_minhash.jaccard(minhash)
    print(f"与 sentence 相似的句子 {result} 的相似度分数为: {jaccard_similarity}")
# output与 sentence 相似的句子 8 的相似度分数为: 0.8046875
```


几种常用的ANN算法:

1. LSH:将相似输入映射到同一个存储桶来实现“相似输入hash到相同桶”。
2. ANNOY:核心数据结构是随机投影树,非叶节点表示划分输入空间的超平面。
3. HNSW:受小世界网络启发,在层次结构中创建数据点间的快捷方式。
4. FAISS:基于高维空间内节点间距离近似遵循高斯分布的假设进行向量量化。
5. ScaNN:其创新之处在于采用各向异性向量量化,使内积尽可能接近原始距离。
