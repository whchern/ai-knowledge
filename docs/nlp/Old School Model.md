---
title: "Old School Model"
order: 1
updated: 2026-03-05
---

## N-gram Model

收集不同n-garm词的频率统计量，并用于进行下一词预测

- Markov assumption:$P(w_1, w_2,...,w_n)\approx \prod_{i}P(w_i|w_{i-k},...,w_{i-1})$


$$P(w_i|w_1,w_2,...,w_{i-1})\approx P(w_i|w_{i-k},...,w_{i-1})$$


- Bigram(N=2):


$$P(learn|Never,too,late,to)\approx P(learn|to)=\frac{count(to\; learn)}{count(to)}$$


- Trigram(N=3):


$$P(learn|Never,too,late,to)\approx P(learn|late,to)=\frac{count(late\; to\; learn)}{count(late\; to)}$$


 缺点：

- 需要保存所有可能的n-garm的计数，所以模型的大小$O(e^n)$
- 没有捕获词与词间的相似度。
