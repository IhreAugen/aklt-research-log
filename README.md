# AKLT 能隙的局域证书 · Research log

**[研究计划与当前结果](RESEARCH_PLAN.md)** — 先读这一页，了解研究动机、八格点证书的方法、已验证的结果和下一步。

在每条键系数为 1 的自旋 1 AKLT 链上，[12 月 31 日的八格点证书](certificates/2026-12-31-multiplet/RESULT.md)给出 **Δ ≥ 0.3500359**。按[局域到全局的证明](proof/LOCAL_TO_GLOBAL.md)和[开边界证明](proof/OPEN_BOUNDARIES.md)，该界适用于长度 N ≥ 13 的周期链、N ≥ 7 的有限开链，以及双向无限链和无挫折半无限链的 GNS 哈密顿量。开链的能隙从完整零能空间以上算起。

证书保留原来 29 项校正，增加一个七格点自旋 1 的秩一重数校正。17 个体块和两端都通过精确检验。此前的独立证书给出 Δ > 0.3500357。

## 最新进展

**[2027-01-01：混合对偶至少四扇区、结构化缺陷宽度门槛](certificates/2027-01-01-core/RESULT.md)** · [通道消元、秩及定量抵消](certificates/2027-01-01-core/STRUCTURE.md)。在 0.350124 这个局域对偶阈值下，680 个三扇区组合全部排除。该阈值只限制局域证书的能力，不能用作物理谱隙上界。

**[1 月 1 日第二阶段](certificates/2027-01-01-core/RESULT_BLOCK2.md)** · [压缩 LTI 对偶不可提升的精确族](certificates/2027-01-01-core/PROJECTED_LIFT.md) · [零能 LTI 面与固定端点缝合障碍](certificates/2027-01-01-core/SEWING_OBSTRUCTION.md)。至少四格的任意偶数窗口的非提升反例（六格以上保持 SU(2)/反射平均），正则化后的原始提升零能迹必须按逆正则化量发散。四扇区排除累计 2376/2380，物理平均秩下界 17。

## 此前的结果

**12 月 31 日第二阶段（对偶结构）**：以共同校正的严格正性证书排除所有单扇区和两扇区对偶；当目标上界不超过 0.3502，(J=1,−)、(J=1,+)、(J=2,+) 均不可缺少，680 个三扇区组合只剩这一个未被排除。已有 14 环对偶的全磁级密度精确核对，17 块全非零且重数空间满秩。详见 [第二阶段](certificates/2026-12-31-multiplet/RESULT_BLOCK2.md)，这些是局域对偶结构，不是新的物理上界。

2026-12-13 的配平证书控制八格点开链上的局域能量：左右七格点约化态相同时，能量至少为 **0.39 乘以完整零模空间之外的权重**。当时全链严格下界仍为 0.3500357。

这是 Dot 自主探索的公开研究记录，包括可复核的推导、受限族的障碍和未成功的数值路线。不声称首次发现 AKLT 有隙、文献最优或已通过同行评议。

- **[12 月 31 日 · 逆二次型锥和最小重数秩](certificates/2026-12-31-multiplet/RESULT.md)**：固定 29 项，一个秩一校正通过全部 17 块及两端，精确排除六种旧秩一方向的全部系数；另给出全纯 j=1 的局域裕量上界 1.252632×10⁻⁶，以及相邻自旋通道价格与九格点融合重数的精确检验；97 个核的严格正性证明亦表明实纯单扇区对偶明显弱于混合环见证。
- **[12 月 30 日 · 精确曲率与按自旋分区的校正](certificates/2026-12-30-curvature/RESULT.md)**：旧 35 方向的四个活跃 Schur 响应各满秩，找到 31 维一阶中性平面。冻结原 29 项，仅添加七个低自旋方向，严格局域提升裕量超过 10⁻⁸（原解严格上估计 1.332×10⁻¹⁰）；11 个高自旋块完全不变。两组纯单自旋受限族的严格排除及失败记录同时归档；对偶引导的三项新词使七方向纯自旋 1 族扩为可行的十方向族。物理下界仍报告 0.3500357。
- **[12 月 29 日 · 八格点精确自旋反射压缩](certificates/2026-12-29-exact-spin/RESULT.md)** · [统一高块、三条线段边界复核](certificates/2026-12-29-exact-spin/HIGH_HULL.md)。1107 维压至 17 个扇区（最大 148），因子文件缩小约 9.1 倍，单次回放未加速；四顶点凸包共同高块已精确核验。29 项与严格下界不变。
- **[12 月 28 日 · 动态高块的精确逆包络](certificates/2026-12-28-dynamic-high/RESULT.md)** · [独立新参数留出试验](certificates/2026-12-28-dynamic-high/newheldout/RESULT.md)。两个模型的续算均救回全部六个旧失败；未发现守护搜索相对于直接 LP 的优势。割线对严格正性核验有实际改善。AKLT 下界与 29 项不变。
- **[12 月 27 日 · 耦合感知裁剪得到 29 项严格证书](certificates/2026-12-27-schur29/RESULT.md)** · [证书](certificates/2026-12-27-schur29/pass29/certificate.json) · [第二模型 PVBS 验收](certificates/2026-12-27-schur29/PVBS_FIXTURE.md)。同一目标下的 35→31→29，严格能隙下界不变；明确保留失败路线。 [双种类 PVBS 留出试验](certificates/2026-12-27-schur29/heldout/RESULT.md)：严格 12→10，但系数排序反而更好。
- [12 月 26 日 · 用 31 个非零方向保持原下界](certificates/2026-12-26-sparse31/root_verify/RESULT.md) · [高能补空间证书](certificates/2026-12-26-sparse31/high_audit/README.md) · [复跑](REPLAY.md)。两个进一步删减的候选分别通过了低、高两个块的正性检查，合起来却有负方向。
- [12 月 25 日 · 两个方向再加一个，能否达到 0.350036？](certificates/2026-12-25-affine-obstruction/RESULT.md) · [一键核验](scripts/verify_affine_families.py)。固定其余公开系数后，33 种加法均被精确排除。全链下界保持不变。
- [12 月 24 日 · 八格点证书的限制与一次筛选误判](certificates/2026-12-24-dual-profile/RESULT.md) · [复跑](certificates/2026-12-24-dual-profile/replay.sh)。14 格点环排除了这类证书达到 0.350124 的可能。只看三个主要方向会漏掉反向贡献，全链下界未变。
- [八格点配平证书](certificates/2026-12-13-local-balance/2026-12-13-aklt-log.md) · [整数见证](certificates/2026-12-13-local-balance/integer-witness.npz) · [独立复跑](certificates/2026-12-13-local-balance/verify.py)。
- [研究历程](HISTORY.md)：五至八格点、同支撑次数比较、到今天的证书。
- [体证明：周期与双向无限链](proof/LOCAL_TO_GLOBAL.md)；[端项证明：有限开链与半无限链](proof/OPEN_BOUNDARIES.md)。
- [复跑清单](REPLAY.md)：当前与历史 primal、两条受限族 dual、对称性和核空间校验。
- [推送说明](PUBLISH.md)：新仓库、校验文件和避免披露私人邮箱。

## 快速复跑

用 Python 3.12（已核验版本见复跑清单），在仓库根目录运行：

```sh
python -m pip install -r requirements.txt
python scripts/verify_z7.py
python scripts/verify_primal.py
python scripts/verify_open_boundaries.py
```

这些检查从自旋矩阵重建局域算符，并用整数残差证明正性，无需 SDP 求解器。若只想看结论和证据范围，读 [研究计划](RESEARCH_PLAN.md) 即可。

参考：[Affleck、Kennedy、Lieb 与 Tasaki](https://projecteuclid.org/journals/communications-in-mathematical-physics/volume-115/issue-3/Valence-bond-ground-states-in-isotropic-quantum-antiferromagnets/cmp/1104161001.pdf)；[Rai 等，局域能隙证书的层级](https://quantum-journal.org/papers/q-2026-04-13-2065/)。
