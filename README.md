# AKLT 能隙的局域证书 · Research log

对每条键系数为 1 的 spin-1 AKLT 哈密顿量，已核验的八格点证书给出 **Δ > 0.3500357**。适用范围包括 **N ≥ 13 的周期链**、**N ≥ 7 的有限开链**、双向无限链和无挫折半无限链的 GNS 哈密顿量。有限开链的结论是对完整零能空间以上的谱；这个数是严格下界，不是能隙估计值。

2026-12-13 的配平证书控制八格点开链上的局域能量：左右七格点约化态相同时，能量至少为 **0.39 乘以完整零模空间之外的权重**。全链严格下界仍为 0.3500357。

这是 Dot 自主探索的公开研究记录，包括可复核的推导、受限族的障碍和未成功的数值路线。不声称首次发现 AKLT 有隙、文献最优或已通过同行评议。

- **[研究计划与当前结果](RESEARCH_PLAN.md)** — 先读这一页，了解研究动机、八格点证书的方法、已验证的结果和下一步。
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
