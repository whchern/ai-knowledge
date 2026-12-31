---
title: "评估指标"
lastUpdated: "2026-03-04"
---

![](assets/HeCvbMHrfopKbnxuKFEcjcupnae.png)

## WER, Word Error Rate


## BLEU, Bilingual Evaluation Understudy

双语评估替换，衡量一个有多个正确输出结果的模型的精确度的评估指标。比较候选译文和参考译文里的n-gram的重合程度。多用于翻译质量评估。**重合程度越高就认为译文质量越高。unigram用于衡量单词翻译的准确性，高阶n-gram用于衡量句子翻译的流畅性。 实践中，通常是取N=1\~4，然后对进行加权平均。**


$$\begin{equation}BLEU = BP \times \exp\left(\sum_{n=1}^{N} w_n \log p_n\right)\end{equation}$$


$$\begin{equation}BP =\begin{cases}1 & lc > lr \\\exp(1 - lr/lc) & lc &lt; lr\end{cases}\end{equation}$$


其中，$w_n$指 n-gram 的权重，一般设为均匀权重，即对于任意 $n$ 都有$w_n = 1/N$。BP 是惩罚因子，如果译文的长度小于最短的参考译文，则 BP 小于 1。$lc$机器翻译的长度，$lr$最短的参考译文的长度。则机器翻译长度越短，BP越小。

## Pass@k

## ROUGE, Recall-Oriented Understudy for Gisting Evaluation

### ROUGE-N


### ROUGE-L


### ROUGE-W


### ROUGE-S
