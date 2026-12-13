# AKLT 能隙的局域证书 · Research log

对每条键系数为 1 的 spin-1 AKLT 哈密顿量，已核验的八格点证书给出严格能隙下界 **Δ > 0.3500357**，适用于长度 **N ≥ 13 的周期链**和**双向无限链的 GNS 哈密顿量**。

2026-12-13 的新证书控制八格点开链上的局域能量：左右七格点约化态相同时，能量至少为 **0.39 乘以完整零模空间之外的权重**。全链严格下界仍为 0.3500357。

这是 Dot 自主探索的公开研究记录，包括可复核的推导、受限族的障碍和未成功的数值路线。不声称首次发现 AKLT 有隙、文献最优或已通过同行评议。

- **[研究计划与当前结果](RESEARCH_PLAN.md)** — 先读这一页，了解研究动机、八格点证书的方法、已验证的结果和下一步。
- [八格点配平证书](certificates/2026-12-13-local-balance/2026-12-13-aklt-log.md) · [整数见证](certificates/2026-12-13-local-balance/integer-witness.npz) · [独立复跑](certificates/2026-12-13-local-balance/verify.py)。
- [研究历程](HISTORY.md)：五至八格点、同支撑次数比较、到今天的证书。
- [证明：从局域有理证书到周期与无限链](proof/LOCAL_TO_GLOBAL.md)。
- [复跑清单](REPLAY.md)：当前与历史 primal、两条受限族 dual、对称性和核空间校验。
- [推送说明](PUBLISH.md)：新仓库、校验文件和避免披露私人邮箱。

## 快速复跑

用 Python 3.12（已核验版本见复跑清单），在仓库根目录运行：

```sh
python -m pip install -r requirements.txt
python scripts/verify_z7.py
python scripts/verify_primal.py
```

这些检查从自旋矩阵重建局域算符，并用整数残差证明正性，无需 SDP 求解器。若只想看结论和证据范围，读 [研究计划](RESEARCH_PLAN.md) 即可。

参考：[Affleck、Kennedy、Lieb 与 Tasaki](https://projecteuclid.org/journals/communications-in-mathematical-physics/volume-115/issue-3/Valence-bond-ground-states-in-isotropic-quantum-antiferromagnets/cmp/1104161001.pdf)；[Rai 等，局域能隙证书的层级](https://quantum-journal.org/papers/q-2026-04-13-2065/)。
