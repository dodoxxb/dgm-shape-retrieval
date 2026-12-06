# 重新审视三维形状检索中的描述符评估

Zhicheng Du<sup>1</sup> · Changyue Liu<sup>2</sup> · Wenji Xi<sup>3</sup> · Zhaotian Xie<sup>1</sup> · Zhuo Deng<sup>1</sup> · Ziheng Zhang<sup>1</sup> · Yang Liu<sup>1</sup> · Lan Ma<sup>1,†</sup>

<sup>1</sup> 清华大学深圳国际研究生院 · <sup>2</sup> Guangzhou International Economics College · <sup>3</sup> 谢菲尔德大学 · <sup>†</sup> 通讯作者

[English](README.md) · [arXiv 预印本](https://arxiv.org/abs/2605.29004) · [复现实验](docs/REPRODUCE.md) · [评估协议](docs/PROTOCOL.md) · [数据与致谢](docs/RESOURCES.md)

**不改描述符，也可能改变描述符的排名。** 这个 CPU 检索基准把局部描述符、全局编码器和图库规则拆开比较，再检验源集选好的配置能否不经重新拟合，用到另一套数据上。

<p align="center">
  <img src="docs/figures/tosca_gallery_reversal.png" width="600" alt="TOSCA 上，仅将图库规则从 Direct 换为 G1，WKS96 和 Self96 的排名就反转。">
</p>

*论文图 1。对同一批 TOSCA 开发查询，G1 只改图库：把每个图库编码与它最近的另一条图库编码融合，不改查询编码。纵轴放大了小幅反转，不作显著性推断。*

## 主要结果

| 问题 | 受控结果 | 适用边界 |
| --- | --- | --- |
| 源集选好的配置能迁移吗？ | 两个配置在 TOSCA 相差不到 0.001 mAP，冻结后在 FAUST-Reg 相差 0.0665。 | 两套数据的形状分布和相关性定义都变了。 |
| 同一批扩散场能否读出更好的特征？ | 把 DGM 的跨种子矩换成 Self96 的自响应读出，FAUST-Reg mAP 从 0.402 升到 0.769。 | 固定两步扩散场；各描述符按同一流程分别拟合自己的编码器。 |
| 审计能否指导改进 WKS？ | 源集选定 WKS48 平滑，在相同 G1 规则下，冻结迁移到 FAUST-Reg 的 mAP 从 0.624 升到 0.698。 | 其他读出和图库变体并未稳定提高迁移表现。 |
| 留一评测能否更省时间？ | 两近邻缓存与逐次重建在 6,408 次真实排序中完全一致；1,024 条合成编码的完整 G1 留一评测由 18.62 秒降到 0.56 秒。 | 从已有编码计时，不代表网格提取或线上单查询提速。 |

FAUST-Reg 按身份检索，TOSCA 按类别检索；迁移是把源集选定的配置用于目标集内部检索，不是跨两个数据集找同一个形状。HKS（热核签名）、WKS（波核签名）和 DGM（扩散测地矩）不需要监督训练，但 VLAD（局部聚合描述符向量）和 PCA（主成分分析）仍需在源集辅助形状上拟合。

## 快速复现

在 Linux 和 Python 3.13 上验证。安装 `requirements.txt` 后，测试不需要真实网格或 GPU：

```bash
python -m unittest discover -s tests -v
```

按[数据准备说明](docs/REPRODUCE.md#data)从原作者处获取网格并整理后，运行四种图库规则对照：

```bash
python -m dgm extract --data data --features features --workers 4
python -m dgm audit --features features --output runs/gallery
```

`gallery_choices.csv` 给出源集选定配置在目标集上的结果，`all_cells.csv` 保留完整对照。更多命令见[复现实验](docs/REPRODUCE.md)；[补充实验协议](docs/SUPPLEMENTARY_PROTOCOL.md)说明其他消融的设置和范围。本仓库不分发原始网格、特征缓存、模型参数或演示文件。

## 引用

本仓库对应 arXiv 修订稿，v2 公布后优先引用 v2，并注明使用的代码版本。[BibTeX 示例](README.md#citation)和 [`CITATION.cff`](CITATION.cff)使用相同的 v2 标题与作者顺序。

## 致谢与许可

感谢 FAUST、TOSCA 的作者和所用开源软件的维护者。原始资源链接及其用途见[数据与致谢](docs/RESOURCES.md)和 [NOTICE](NOTICE)。本项目原创代码采用 [Apache-2.0](LICENSE)；该许可证不涵盖论文、第三方软件或数据集。
