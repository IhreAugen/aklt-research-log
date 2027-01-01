# 整数复跑

已核验环境：Python 3.12、NumPy 2.3.5、SciPy 1.17.0、SymPy 1.14.0。复跑只需 CPU。完整 primal 检查会做维数 1,107 的整数矩阵乘法，可能需要一分钟或更久。不需要网络、Mathematica 或 SDP 求解器（如依赖已安装）。

```sh
python -m pip install -r requirements.txt
python scripts/verify_z7.py
python scripts/verify_span.py
python scripts/verify_primal.py
python scripts/verify_open_boundaries.py
python scripts/verify_primal.py certificates/2026-11-26-0350034-one-quartic
python scripts/verify_dual.py history/cubic-separation.json
python scripts/verify_dual.py history/two-bond-quartic.json
```

另可向 `verify_primal.py` 传入 `certificates/` 下其他快照路径。本包的 `factor.npz` 只含整数矩阵，不含 pickle 或 Python 对象；核验代码用 `allow_pickle=False`。算符从本地投影矩阵和数据重建，不信任外存的浮点或整数算符矩阵。结构检查使用 Python 整数、分数和有限域消元；primal 使用经过整数溢出界检查的分块乘积；dual 重新计算每个见证的全部整数/有理矩，再核对权重、消去和上界。运行脚本时不要使用关闭断言的 `python -O`。

### 预期输出

- **当前 primal**：维数 1,107；局域 lift 的严格正裕量约 $`2.3735350953\times10^{-10}`$；设计目标 $`3500357/10^7`$。
- **端项**：393 维；[固化因子和精确验证输出](certificates/2026-12-08-open-boundaries/)；默认只复核、不生成。开链与半无限链的严格下界同时依赖原体证书与端项证书。
- **字典**：三次、至多两键的四次、当前 primal 的纯词秩为 26、28、34；固定的 $`Z_7`$ 方向在各自空间之外。
- **结构**：七格点完整约束秩模 101 为 2183；MPS 核为 4 维，固定校正杀掉该核并与总角动量对易。
- **三次与两键四次 dual**：分别重建 812、930 项矩；得到约 0.350033195548 和 0.350033597982。这两个是局域字典上界。

[本次实际复跑输出](history/replay/)；[核验与全局推论之间的证明](proof/LOCAL_TO_GLOBAL.md)。

12 月 15 日发布时复跑了七格点结构、当前八格点体证书、393 维端项证书和 12 月 13 日的局域配平证书。端项复跑结果与[归档的精确验证输出](certificates/2026-12-08-open-boundaries/verification.json)一致。

## 八格点开链配平证书

在仓库根目录用 NumPy 和 SciPy 运行：

```sh
OPENBLAS_NUM_THREADS=1 python certificates/2026-12-13-local-balance/verify.py --independent
```

程序用两套构造核对局域投影，并复核 1,107 维磁化零块上的整数矩阵见证。预期得到精确下界 39/100，以及未加权八格点开链的精确变分上界 103752178279636/273500501656707。发布前复跑与[包内记录](certificates/2026-12-13-local-balance/replay.json)一致。[证书推导](certificates/2026-12-13-local-balance/2026-12-13-aklt-log.md)

## 12 月 24 日的八格点对偶诊断

在根目录执行以下命令。除 Python、NumPy 和 SciPy 外，还需要 Node.js 和 POSIX shell。此次使用 Node.js 24。脚本在临时目录生成向量和中间矩阵，退出时清理。

```sh
sh certificates/2026-12-24-dual-profile/replay.sh
```

依次重建 14 格点环、计算磁化分解、核验三个扇区的有理界、测试 34 个方向，再独立复核 0.3500357 正证书。预期末行以 **PASS ring moments** 开头。此次 5 份 JSON 全部逐字节一致。不同特征向量求解器可能翻转向量符号，脚本会提示文件差异。若出现提示，应对照有理数与向量再判断。浮点谱只用于选取候选向量。[推导与文件说明](certificates/2026-12-24-dual-profile/RESULT.md)

单独检查原正证书可执行以下命令。脚本将整数拆成 12 位有符号数字。每项乘积及部分和的绝对值至多为 $`1107\cdot4095^2<2^{53}`$，因此 binary64 可精确计算这些整数点积。之后用大整数重建 Gram 矩阵并比较有理余量。原验证器保持不变。

```sh
python3 scripts/verify_primal_exact_binary64.py
```

## 12 月 25 日 · 仿射族的精确排除

在仓库根目录安装上文 Python 依赖并准备 Node.js，运行

```sh
python3 scripts/verify_affine_families.py
```

[入口脚本](scripts/verify_affine_families.py)校验[归档清单](certificates/2026-12-25-affine-obstruction/SHA256SUMS)，比对公开基准，检查第三方向恰好覆盖 32 个字和 Z7 各一次。随后运行[独立有理数复核](certificates/2026-12-25-affine-obstruction/replay_exact.py)，核对 0.3500357 的 Gram 因子，在临时目录重建 14 格点整数见证。预期末行为 `PASS 1 line + 1 plane + 33 distinct extensions, public primal and ring witness`。

[实验记录](certificates/2026-12-25-affine-obstruction/RESULT.md)同时保留数值搜索、负对照和原始日志。只有重新生成候选时才另需 SymPy，请在实验目录的副本里进行。归档中 prior 目录保存当时的输入，12 月 24 日的完整复跑步骤见上节。

## 12 月 26 日 · 稀疏证书和跨块耦合

在仓库根目录安装上面的依赖后执行。保留两个子目录的相对位置，检查依赖 Python 断言，请勿使用 `-O` 或设置 `PYTHONOPTIMIZE`。

```sh
d=certificates/2026-12-26-sparse31
(cd "$d/root_verify" && sha256sum -c SHA256SUMS)
(cd "$d/high_audit" && sha256sum -c SHA256SUMS)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B "$d/high_audit/replay.py"
```

预期看到四次 `PASS exact primal`、两次四阶压缩正定但完整 Rayleigh 商为负、三次 `PASS exact complement`。[联合脚本](certificates/2026-12-26-sparse31/high_audit/replay.py)先执行原验证，再核对目标、字典、系数与四个整数向量。与[示例输出](certificates/2026-12-26-sparse31/high_audit/full_replay.log)比较即可，无需重跑数值优化。[原始实验](certificates/2026-12-26-sparse31/root_verify/RESULT.md)和[补充证明](certificates/2026-12-26-sparse31/high_audit/README.md)按时间先后阅读。

## 12 月 27 日 · 耦合感知 29 项证书与 PVBS 验收

从仓库根目录运行。[当天复跑入口](certificates/2026-12-27-schur29/replay.py)核对当日与前一天清单、原高块证书及正负低空间对照，调用不经改写的完整整数验证器重建 29 项证书，再以冻结的整数高空间近似解重建 exact Schur 残差夹逼，最后重跑已知可解 PVBS 模型的全部验收。无需数值优化或 SDP 求解器。

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B certificates/2026-12-27-schur29/replay.py
```

预期结尾为 `PASS all exact AKLT certificate and PVBS acceptance checks`。29 非零系数的严格裕量 4.504374323231872e−11。PVBS 1275 个主子式、5 组端点/对偶、20 个周期与 20 个开链例全部通过。双种类 PVBS 留出试验另重建 108 个相邻主子式、严格 12 项基准和 7 个 10 项因子；结果绑定排序的 5/6、3/6、3/6 计数。参见[严格因子](certificates/2026-12-27-schur29/pass29/certificate.json)、[当日实验](certificates/2026-12-27-schur29/RESULT.md)、[验收数学推导](certificates/2026-12-27-schur29/PVBS_FIXTURE.md)。三种排序与后验修复属于可复现数值候选生成，在仓库完整副本内运行 `matched_selection.py`、`local_schur_refit.py`、`matched_repair.py`；浮点结果可能有平台差异。不要覆盖冻结证据。原基准和历史因子沿用 12 月 26 日目录。独立留出模型来源、预注册、全部失败及复跑见 [双种类结果](certificates/2026-12-27-schur29/heldout/RESULT.md)。

## 核对文件完整性

在 Linux 用 `sha256sum -c SHA256SUMS`，在 macOS 用 `shasum -a 256 -c SHA256SUMS`。更改任一追踪文件后应更新清单，清单不包含自身。历史输出和当前证书不依赖私人路径或外部凭据。

## 12 月 28 日动态高块证书与新模型

在仓库根路径执行（不重新求解 LP，不生成新因子）：

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd certificates/2026-12-28-dynamic-high
python exact_replay.py
python exact_inverse_envelope.py
cd newheldout
python exact_certificate.py baseline_exact
python exact_replay.py
python exact_inverse_envelope.py
```

原模型 9 个唯一新因子、126 个逐扇区精确割线检查；新模型基准 12 词、17 个唯一 10 词因子、另外 126 个逐扇区检查。新模型的割线充分判据为 5/6，不能将其失败视为真正负性。复跑只读取保存的有理向量与完整因子；搜索代码另存。参见 [原模型与理论](certificates/2026-12-28-dynamic-high/RESULT.md) 和 [新参数对照](certificates/2026-12-28-dynamic-high/newheldout/RESULT.md)。

## 12 月 29 日八格点精确分块与凸包核验

在仓库根目录设 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1，执行：

    python -B certificates/2026-12-29-exact-spin/exact_spin.py
    python -B certificates/2026-12-29-exact-spin/exact_spin.py --reflection
    python -B certificates/2026-12-29-exact-spin/exact_spin.py --reflection --family-audit
    python -B certificates/2026-12-29-exact-spin/exact_spin_slow.py --reflection
    python -B certificates/2026-12-29-exact-spin/exact_spin.py --reflection --high-hull
    python -B certificates/2026-12-29-exact-spin/exact_spin.py --reflection --hull-repair
    python -B certificates/2026-12-29-exact-spin/exact_spin.py --reflection --hull-scan
    python -B certificates/2026-12-29-exact-spin/exact_spin.py --reflection --boundary-audit

前四项精确重放 9/17 块正性及四个正负控制。第五项整体高块守护预期 False（失败保留），第六/七项预期 True 且 4 顶点正负符号正确，三线段夹逼宽度 2^-20，最后一项直接独立核验 3 个正端和 3 个负端。复跑不要加 --generate 或 --scan-generate。不调用生成阶段的 Cholesky/特征值算法。详见 [分块](certificates/2026-12-29-exact-spin/RESULT.md) 与 [高块](certificates/2026-12-29-exact-spin/HIGH_HULL.md)。


## 12 月 30 日曲率及自旋分区

仓库根目录设单线程，然后进行既有高块守护及新证明的精确重放（均不调用 LP/浮点谱/Cholesky）：

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B scripts/verify_z7.py
python -B certificates/2026-12-29-exact-spin/exact_spin.py --reflection --hull-repair
python -B certificates/2026-12-29-exact-spin/exact_spin.py --reflection --curvature-audit
python -B certificates/2026-12-29-exact-spin/exact_spin.py --reflection --dual-expand --full-j1-audit --full-space-audit
```

预期最后一项完整核验 18 个低自旋过滤种子、20 个新增非零过滤方向与原 35 方向的独立性、旧字典高块限制满秩、43 项及 36 项精确因子各 17 块、36 项的独立 1107 维积基因子、纯自旋 0 的全族障碍和七个选定自旋 1 方向的无盒限制对偶，并从原积基核对 8 个整数见证；再核验三个对偶引导三次字构成的纯自旋 1 扩展正证书与完整自旋 1 基的对偶响应。物理提升裕量严格大于 10⁻⁸，原 29 项解的精确上估计 1.3316610994×10⁻¹⁰。最后的精确对偶值约 8.932508775×10⁻⁹，严格低于目标。参见 [当日说明](certificates/2026-12-30-curvature/RESULT.md)。不加 `--generate`、`--sparse-generate` 或 `--j1-generate`。

## 12 月 31 日重数秩、逆二次型锥及端项

从仓库根目录执行（所有冻结向量、整数合同、因子和有理解重新核验，不执行数值搜索）：

```sh
sh certificates/2026-12-31-multiplet/replay.sh
```

如只需新秩一较强裕量与两端的独立复跑：

```sh
OPENBLAS_NUM_THREADS=1 python -B certificates/2026-12-29-exact-spin/exact_spin.py --reflection --multiplet-target-sweep
OPENBLAS_NUM_THREADS=1 python -B certificates/2026-12-29-exact-spin/exact_spin.py --reflection --multiplet-sweep-boundary
```

预期 17 块严格正裕量超过 2×10⁻⁷，两端超过 19×10⁻⁶。其他检查包括 2016 维对偶秩及物理价格、四/三方向对照、四负基准与低秩 Schur 惯性、六固定单方向全域系数排除、真正秩一候选的连续区间、全部 j=1 消去见证、邻接通道价格、实际九格点融合秩，以及全自旋纯态核枚举所得三个精确见证和 97 个核在 0.38 处的严格分离证书。只有带相应 --generate 标志时才重做冻结证书候选生成，发布核验不要使用该标志。另有明确命名的 --multiplet-escape-preflight 与 --multiplet-escape-search 是有界数值探索（不是本复跑入口的一部分）。[结果和适用范围](certificates/2026-12-31-multiplet/RESULT.md)。

## 12 月 31 日第二阶段：对偶秩、必要扇区与权重

从仓库根目录运行：

    sh certificates/2026-12-31-multiplet/replay_block2.sh

独立核验单块秩一/二重构、跨块秩二见证、17 个独立正证书、群/对/三元覆盖、14 环全部磁级、模素数满秩、两种定量权重界、0.3502 三必要块、两个精确秩三见证、0.350124 的已有覆盖；以及 45 个已知可解 PVBS 对照。不要加生成选项。有限有理网格的未通过分支不作为精确不可行性结论。[第二阶段](certificates/2026-12-31-multiplet/RESULT_BLOCK2.md)。


## 2027-01-01 第一阶段：完整通道消元与结构化缺陷

[结果](certificates/2027-01-01-core/RESULT.md) · [结构证明](certificates/2027-01-01-core/STRUCTURE.md)。在原 requirements.txt 基础上安装新目录 requirements-extra.txt 的 FLINT/MPMath。

```bash
sh certificates/2027-01-01-core/replay.sh
```

默认只独立重建已有证据、系数和精确 Gram 因子；不启动新优化。完整缺陷约束与 Krylov 商为整数重放，主子式不依赖浮点广义本征值。数值 Newton 候选、失败及线搜索记录单独保留。


## 2027-01-01 第二阶段：有限 LTI 对偶非提升族

[结果](certificates/2027-01-01-core/RESULT_BLOCK2.md) · [精确提升判据](certificates/2027-01-01-core/PROJECTED_LIFT.md) · [确定性缝合障碍](certificates/2027-01-01-core/SEWING_OBSTRUCTION.md)。同一 replay.sh 新增完整四扇区严格正性复核和五个偶数窗口的整数反例、四格点线性提升/Schur 复核、有理 MPS 迹距离和质量夹逼；无重新运行数值优化。
