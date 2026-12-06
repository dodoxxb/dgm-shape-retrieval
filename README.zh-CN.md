# 重新审视三维形状检索中的描述符评估

[English](README.md) | [预印本](https://arxiv.org/abs/2605.29004) | [复现实验](docs/REPRODUCE.md) | [评估协议](docs/PROTOCOL.md)

检索分数不是描述符独立的成绩。这个项目把局部描述符、全局编码器和图库规则拆开评估，再检查在一个数据集上选好的配置是否能迁移到另一个数据集。

- **描述符**：HKS（热核签名）、WKS（波核签名）、DGM（扩散测地矩）和基于同样扩散计算的 Self96 自响应读出。
- **编码器**：VLAD（局部聚合描述符向量）与 PCA（主成分分析）只在源数据集辅助形状上拟合。这里不训练监督描述符，但编码器确实需要拟合。
- **检索**：Direct 使用原图库编码；G1 把每个图库编码与图库内最近邻相加并归一化。先排除当前查询，再建邻居关系；不更新查询编码。
- **迁移**：在源集比较配置并冻结，再在目标集内部检索和评分。FAUST-Reg 的相关性定义为同一身份，TOSCA 为同一类别。这不是从 FAUST 去 TOSCA 找同一个人。

从仓库根目录安装 `requirements.txt` 后，无需真实数据即可运行：

```bash
python -m unittest discover -s tests -v
python -m tools.benchmark_gallery --sizes 128 512 --repeats 3
```

[复现实验](docs/REPRODUCE.md)给出真实网格的准备方法、主实验和 WKS 尺度读出的命令。本仓库提供核心干净检索比较，不包含预印本中全部历史消融脚本。不随包提供原始网格、特征缓存、模型参数或演示文件。开源许可证需作者确认，见 [`LICENSE_PENDING.txt`](LICENSE_PENDING.txt)。
