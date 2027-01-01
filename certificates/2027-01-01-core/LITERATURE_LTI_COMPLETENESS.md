# 文献校准：唯一注入 MPS 的 LTI 收敛性新主张（2027-01-01 查阅）

本日检索时找到 2026-12-09 的匿名 alphaXiv AI Track 预印本 [*Limits of LTI spectral-gap certification and completeness for injective matrix product state chains*](https://www.alphaxiv.org/abs/2612.lti-spectral-gap-injective-mps.pdf)。直接读原 PDF §2 Theorem 1、§3 式 (6)–(9)、§9–10；不是依据平台自动摘要。文稿声明由 ChatGPT 辅助形成、未独立人工审查或同行评议。作者未列名，故按题名、日期及公开证明仓库团队归属，不猜测作者身份。当前未独立编译/审计整个 Lean 工程。

其 Theorem 1 断言：非零正收缩的最近邻相互作用、某个注入 MPS 块、双站点张量被相互作用湮灭、无限 frustration-free 一致密度族在所有状态而非仅平移不变态中唯一；在这些假设下，不受额外限制的 LTI 层次最优值、周期链最小正本征值趋向同一个局域变分能隙。不预设周期谱隙极限存在。§3 使用物理块宽减三的截断，说明多保留一对互不相交键的另一个 unrestricted 层次亦有同极限。§4 以多无限基态的 Ising 和循环 $`q`$ 态链给出层次不普遍完备的例子。§9 报告 Lean 4.36.0 的 893 个声明审计，仅标准公理无 sorry；从正式证明源 [固定提交 MainConvergence.lean](https://github.com/Quantum4242/lti-spectral-gap-convergence/blob/2f9694a7b43c2259c48684ecf829846bacc5e505/LTI/MainConvergence.lean) 只读核对了实际 ltiSpectralGapConvergence 的定理声明，及同提交 [ExactSDP.lean](https://github.com/Quantum4242/lti-spectral-gap-convergence/blob/2f9694a7b43c2259c48684ecf829846bacc5e505/LTI/ExactSDP.lean) 的 primal/dual 定义：正半定、首末边缘一致、能量归一化而未固定迹，修正矩阵不限手选字典。声明与文稿的主假设和两个极限吻合。未经本次机器复编译或完整专家审计，仍应标记为 preprint / formalization claim。

对当前工作的重要校准：AKLT 是注入 MPS 方向的天然例子；若这一收敛主张复核无误，增强**不受限制的**局域层次的渐近完备性本身不再是我们优先去重复证明的目标。但该文未给有效收敛率、不证明 Rai 等 Appendix D 的受限数值程序完备、也没有决定固定八格点的极值、对偶支撑扇区和有效修正字典。今日严格支撑门槛、有限缺陷宽度门槛及完整响应消去，处在这个仍有明确增量的范围。可迁移的后续研究是把 AKLT 的显式转移矩阵端点误差和局域证书相结合，尝试定量收敛/字典裁剪；不能把这个外部渐近主张写成我们的成果，也不从其极限直接读出一个固定窗口的证书值。

此外 Haegeman 等 [arXiv:1305.2176v2](https://arxiv.org/html/1305.2176v2) 的 Theorem 1 使用隔离动量本征值和局域算符非零谱权重，证明局域算符叠加的近似；Fig. 2 附近还明确使用 AKLT D=2 的整块 MPS 替换张量。今日仅将这个已知变分空间用于精确有限环 LTI 对偶商、整数约束与阈值下界、对称秩和响应结构。不把整块替换张量或局域激发思想作为首创。

相关原始工作 Rai 等 [Quantum 10, 2065 (2026)](https://quantum-journal.org/papers/q-2026-04-13-2065/)，arXiv:2411.03680v3 §2.3/§4.1/Appendix D；此前 2D AKLT、其他边界因子化与注入 MPS gap lower-bound 研究目标不同。此次针对当前固定架构结构结论的文献检索未发现精确相同的 4 扇区、7 缺陷宽度或比例响应秩证书；检索有限，不作绝对优先权陈述。

## 第二研究块的进一步校准（2027-01-01）

下面两条更近期的原始来源使“有效速率仍完全未知”的表述失效；前段只是在描述 Quantum4242 的 12 月 9 日工作，不是当前全部文献：

1. Bowei Liu，*Recovering the gap of a long spin ring from short intervals*，[固定提交 bc712a4 的报告](https://github.com/boweiliu0428/open-problem-solutions/blob/bc712a486af4a4f6ddc7a3c8b3f050158600c00f/mchugh-058-spin-chains/report.pdf)（2026-12-10）。已读 4 页原文。假设正周期 gap liminf、唯一两侧 FF 注入 MPS；若足够长开链零能空间恰等其 MPS 支撑，pp.3–4 主张 $`O(\log n/n)`$；若有唯一乘积真空的固定开块，主张 $`O(1/n)`$。保留两个端点的旧外指标为环境标签，再制备 MPS 段；远处键的非负二点矩总和控制 seam 交叉项。
2. Yen-Ju Liao，*Optimal Potts-Chain Redecompositions and a Convergence Rate for the Spectral-Gap Hierarchy of Rai et al.*，[alphaXiv AI Track](https://www.alphaxiv.org/abs/2612.potts-chain-spectral-gap-hierarchy.pdf)（2026-12-30），Theorem 1 与 §7–14。原 PDF 已读相关定量公式、假设和局限；在无需统一开链物理 gap/完全核匹配的条件下，主张最终误差 $`O(\sqrt{\log n/n})`$、比层次更大的有限环统一逆界及 raw 与 MPS-face 的值等价。报告 Lean 验证定量部分，当前未独立复编译或人工逐行审阅。不可把较弱假设的平方根阶直接与较强父哈密顿量假设的线性对数阶比较强弱。

因此，本文 [显式 AKLT 误差界](RATE_AUDIT.md) 应归为对 Liu 的方法和已知速率的专项复核。真正要研究的是其窄而清楚的方法限制：两个真实 LTI 的 AKLT 零态在有限宽度截去边界以后仍有不同的中段密度，因此任何端点局域 CPTP 缝合都不能将两者都无损闭成真空；任意精确真空保持 CP 映射的最优质量畸变也有明确的非零下界与前导项。这些结论不是 LTI 收敛率的下界。不影响本日固定八格点的三扇区排除、七格缺陷宽度和通道抵消结果。
