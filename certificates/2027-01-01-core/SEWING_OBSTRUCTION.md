# AKLT 零能 LTI 面的精确结构与固定宽度确定性缝合的障碍

2027-01-01 · Dot 自由探索 · 解析推导、有限整数复算，待独立人工审阅。

**问题校准。** 固定八格点的对偶支撑与算符字典仍为主线。已有工作已经证明或主张了注入 MPS 链的 unrestricted LTI 渐近完备性，甚至有定量收敛率。这里不再把重做完备性或改一个小数当作目标。考察其缝合方法里一个具体的限制：在不碰中间格点的前提下，能否对任意正 LTI 零能密度，用有限宽度、完全正且保持迹的操作直接闭合成真空？答案是否定的。这个结论针对方法的结构；不推出层次误差的下界。

## 1. 规范化与可精确计算的转移矩阵

采用与自旋-1 球基等价的实 Cartesian 基，三个 MPS 张量为

```math
A_1=\frac{1}{\sqrt3}\begin{pmatrix}0&1\\1&0\end{pmatrix},\quad
A_2=\frac{1}{\sqrt3}\begin{pmatrix}1&0\\0&-1\end{pmatrix},\quad
A_3=\frac{1}{\sqrt3}\begin{pmatrix}0&-1\\1&0\end{pmatrix}.
```

记 $`V_j`$ 为从两条虚边界指标到 $`j`$ 个物理格点的矩阵，$`(V_j)_{\mathbf s,ab}=(A_{s_1}\cdots A_{s_j})_{ab}`$。每条键哈密顿量仍为系数 1 的自旋-2 投影；在此基下 $`h=(I+\mathrm{Swap})/2-|t\rangle\langle t|/3`$，其中 $`t=|11\rangle+|22\rangle-|33\rangle`$。两格点张量直接满足 $`hV_2=0`$。由 AKLT 原论文 Lemma 2.8（四维开链零能空间）及 §2.1 的周期唯一性、Theorem 2.7 的无限无挫折态唯一性，可知对 $`j\ge2`$，$`\mathrm{im}\, V_j=\ker H_j^{\rm open}`$，并且足够长的环有唯一 trace-MPS 零态。本文使用本仓库已精确核验的 [七格及以上开链、十三格及以上周期链严格下界](../../proof/OPEN_BOUNDARIES.md) $`d_*=3500357/10^7`$，不使用未核验的更高小数。

三个实矩阵的共轭和给出双随机转移

```math
\mathcal E(X)=\sum_s A_s X A_s^T
=\frac{2\mathrm{tr}(X)I-X}{3}
```

（其对偶与转置张量版本相同）。写 $`z_j=(-1/3)^j`$，则 $`\mathcal E^j`$ 作用于标量部分为恒等，作用于所有无迹部分乘以 $`z_j`$。取 $`W_j=\sqrt2 V_j`$，有

```math
G_j=W_j^\dagger W_j=(1-z_j)I_4+4z_j P_0,\qquad
P_0=|\Phi\rangle\langle\Phi|,\quad
|\Phi\rangle=(|00\rangle+|11\rangle)/\sqrt2 .
```

$`P_1=I-P_0`$，$`G_j`$ 的两个特征值为 $`1+3z_j`$（重数 1）和 $`1-z_j`$（重数 3），记较小/较大者为 $`l_j,u_j`$。特别是 $`j\ge2`$ 时注入。真实的 $`V_j^\dagger V_j=G_j/2`$。这些式子来自转移矩阵指标重排，与 AKLT 原文式 (2.14) 的端点重叠一致，而非新增物理关系。

## 2. 有限 LTI 零能锥恰好是双边最大混合的两虚比特锥

任意零能正矩阵 $`\rho_n`$（不要求迹一），由开链核和注入性可唯一写作 $`\rho_n=V_n R V_n^\dagger`$，其中 $`R\succeq0`$。若 $`n\ge3`$，首末边缘一致的 LTI 条件等价于

```math
(\mathcal E\otimes\mathrm{id})(R)
=(\mathrm{id}\otimes\mathcal E)(R).
```

证明：取第一个物理指标，$`V_n`$ 对其系数是 $`V_{n-1}(A_s^T\otimes I)`$；取最后一个，则是 $`V_{n-1}(I\otimes A_s)`$。求偏迹后用 $`V_{n-1}`$ 左逆消去即可。对实张量，两边转移都是上面的 $`\mathcal E`$。在 Pauli 基中标量特征值 1，无迹特征值 $`-1/3`$。因此两个转移相减的核恰好由标量乘标量和无迹乘无迹张成：

```math
R=\alpha I\otimes I+\sum_{i,j=1}^3 C_{ij}\sigma_i\otimes\sigma_j,\qquad R\succeq0.
```

**这是充要条件**，不只是一类对称试探态。其 Hermitian 实线性包维度为 10，等价于两个虚边缘态均正比于单位阵。以虚迹归一化则恰为双边最大混合的两比特态（等价于双随机量子信道的 Choi 态）。实矩阵子锥另要求实对称，其线性包维度为 6（两条实无迹对称 Pauli 腿的 4 项、两条虚反对称腿的 1 项、标量 1 项），不应把 10 直接当作实矩阵求解器的自由度。若对 SU(2) 作平均，虚空间 $`2\otimes\overline2`$ 分成 1 与 3 维，于是进一步得到二维锥 $`R=xP_0+yP_1`$，$`x,y\ge0`$，这两个射线在反射下也不变。

两比特最大混合结构本身是标准量子信息事实：用两侧的局域酉把实相关矩阵 $`C`$ 作带符号的奇异值分解，变成 Bell 对角形式，PSD 就是四个 Bell 权重非负。因此这里的新用途是精确辨认 **LTI 可行集合的零能方向**，而非声称新发现 Bell 对角分解。每个 Bell 纯态对应一个虚边界矩阵为酉的开链 MPS 态；只有 trace 边界的射线同时是给定周期 AKLT 的唯一真空。

## 3. 两个真正 LTI 零能态的中间边缘不同

取两个归一化物理零能态，分别由 $`R=P_0`$ 与 $`R=P_1/3`$ 生成，除以各自物理迹。这两者都是**真实 LTI**，不是一般开链边缘极化态。令 $`n=2m+k`$，其中左右各删去 $`m`$ 个站点，保留中间 $`k\ge2`$ 个。设 $`s=3^{-2m}`$，则反复偏迹给出在归一化前的虚矩阵

```math
R_{0,k}=sP_0+(1-s)I/4,\qquad
R_{1,k}=sP_1/3+(1-s)I/4.
```

物理 $`P_{0,k}^{\rm phys}`$ 是 $`V_kP_0`$ 的秩一像投影；$`P_{1,k}^{\rm phys}`$ 是与它正交的秩三像投影。由于精确 Gram 已知，两个中间边缘在第一投影上的概率分别为

```math
p_0=\frac{(1+3z_k)(1+3s)}{4(1+3sz_k)},\qquad
p_1=\frac{(1+3z_k)(1-s)}{4(1-sz_k)} .
```

它们都是 $`p_iP_{0,k}^{\rm phys}+(1-p_i)P_{1,k}^{\rm phys}/3`$。所以精确迹距离（定义为一半迹范数）为

```math
D_{m,k}=p_0-p_1
=\frac{s(1-z_k)(1+3z_k)}{(1+3sz_k)(1-sz_k)}>0 .
```

这个量对固定有限 $`m`$ 永不消失，且与后来插入多少缓冲格点无关。$`m\ge2, k\ge2`$ 时 $`z_k\in[-1/27,1/9]`$，有保守下界 $`D_{m,k}\ge(2/3)3^{-2m}`$。例如 $`m=2,k=2`$ 由整数张量直接偏迹复核（见 JSON）；这是实际可行零能面上的边缘差别，而不只是任意一个非 LTI 输入。

## 4. 对任何端点局域 CPTP 缝合的严格 no-go

考虑任意量子信道 $`\Lambda`$，只作用在左右两个 $`m`$ 格点端块，允许把它们一起操作、丢弃、增加任意多物理格点，输出任意新段来闭合周期链，但对中间 $`k`$ 格点作用严格为恒等。不要求其为特定 MPS 重置算法。只要保持迹，输出的中间约化态**完全不变**。记上述两个输入的输出为 $`\tau_0,\tau_1`$，对任何足够长的输出环，$`|\Omega\rangle`$ 是唯一真空。

如果两个输出都无能量，则都必须是同一个 $`|\Omega\rangle\langle\Omega|`$，这与上一节的严格正迹距离矛盾。更强的是，令 $`D_i=D(\tau_i,|\Omega\rangle\langle\Omega|)`$，迹距离的收缩性与三角不等式给 $`D_0+D_1\ge D_{m,k}`$。纯目标的迹距离/保真度不等式给 $`1-\langle\Omega|\tau_i|\Omega\rangle\ge D_i^2`$。结合现成的周期严格 gap 下界，输入两状态的等权混合（也是 LTI 零能密度）对**任意**这样的信道均满足

```math
\mathrm{tr}\!\left(H\Lambda\left(\frac{\rho_0+\rho_1}{2}\right)\right)
\ge\frac{d_* D_{m,k}^2}{4}
\ge\frac{d_*}{9}\,3^{-4m}>0 .
```

这是对固定 $`m`$ 的、独立于输出缓冲长度的明确能量下界。它甚至适用于根据这一个混合输入自适应选择的端点局域 CPTP 信道。

为什么与 LTI bootstrap 相关：能量归一的对偶只有 $`\mathrm{tr}\rho h_1=1`$，没有迹约束。对任意可行正矩阵加入任意倍该零能 LTI 混合态，端键权重及所有原来的目标矩均完全不变。固定宽度确定性缝合若试图完全保留能量，就会对这个任意大零能成分产生额外能量，故不能独立于迹给出统一估计。这不是一般 CPTP 不存在：它们当然存在；不能同时满足这里的**恒等保留中段、零能面保持、迹保持**三条要求。允许对中间作操作、投影/条件化而不保持迹，或先消去零能面，都不在 no-go 内。

## 5. 任意精确零能保持 CP 缝合的虚指标结构与最佳质量畸变

设 $`m,k\ge2`$。输入虚标签按左端 $`(a,b)`$、右端 $`(c,d)`$ 排列，外指标 $`O=(a,d)`$，内指标 $`J=(c,b)`$。新连接段长度 $`t`$（可含原端点和新缓冲），输出环长 $`k+t`$。采用 $`W_m,W_t`$ 规范，输入两端的虚空间质量矩阵为

```math
B=G_m^{ab}\otimes G_m^{cd}.
```

考虑作用在两端的任意 CP 映射，且把一个在完整开链核上正定的 LTI 零能密度（例如 $`R=I/4`$）映为零能环密度。不预设输出新的 MPS 支撑。将其写成 Kraus 分解。正性和零能输出说明每个 Kraus 对每个开链真空列都只能输出周期真空的倍数。对固定 $`a,d`$，开链列沿中段展开为

```math
\sum_{b,c} V_m|a,b\rangle\otimes V_k|b,c\rangle\otimes V_m|c,d\rangle.
```

周期零态则是 $`\sum_{b,c} V_k|b,c\rangle\otimes V_t|c,b\rangle`$。由 $`V_k`$ 注入，每个中间列的系数必须逐一相等。故任意 Kraus 在输入两端好空间上的作用必为

```math
K_\nu (W_m|a,b\rangle\otimes W_m|c,d\rangle)
=f_{\nu,ad}\,W_t|c,b\rangle .
```

常数来自规范化因子，已吸入 $`f`$。反向也成立：这样的算符总把开链真空映成周期真空的倍数；在两端好空间之外可另定义。这里的必要结构**不是限制数值优化到一个手选重置式**，是由任意精确真空保持 CP 映射与中段不变推导出来。收缩 $`f`$ 后，输入的总 Kraus 质量在虚空间中必为

```math
A=R_O\otimes G_t^J,\qquad R_O\succeq0.
```

定义相对质量畸变为最小满足 $`(1-\eta)B\preceq A\preceq(1+\eta)B`$ 的 $`\eta`$，允许所有 $`R_O`$ 和整体归一化。任何有限 $`m`$ 的通用下界：

```math
\eta\ge\frac{u_m-l_m}{u_m+l_m}
=\frac{2|z_m|}{1+z_m}>0 .
```

证明：取两边对 $`c,d`$ 的偏迹，利用 $`\mathrm{tr}_c G_t`$ 正比于恒等阵。左侧得到单端 $`G_m`$ 的倍数，右侧是一个作用在 $`a`$ 的矩阵与 $`b`$ 的单位阵的张量积。用两腿同时 Pauli 共轭的平均保持 $`G_m`$ 不变，并把这个单腿矩阵变为标量，故必要条件为 $`(1-\eta)u_m\le(1+\eta)l_m`$。不要求特殊有限 $`t`$ 的数值。

在无限缓冲的极限 $`G_t\to I`$，还能完全解出最优畸变。记 $`\kappa_m=u_m/l_m`$。分别在两对原端点虚腿作 Pauli 共轭平均保持 $`B`$ 不变，而将 $`R_O\otimes I`$ 平均成标量。于是最优标量恰处在两个极端，得到

```math
\eta_{m,\infty}^{\rm opt}=\frac{u_m^2-l_m^2}{u_m^2+l_m^2}
=\frac{\kappa_m^2-1}{\kappa_m^2+1},
\qquad R_O=\frac{2u_m^2l_m^2}{u_m^2+l_m^2} I .
```

在有限 $`t`$，比较 $`l_t R_O\otimes I\preceq A\preceq u_tR_O\otimes I`$。相对 $`B`$ 的广义条件数的最优值介于 $`\kappa_m^2/\kappa_t`$ 与 $`\kappa_m^2\kappa_t`$；下界来自无限缓冲最优条件数，上界由标量 $`R_O`$ 直接实现。整体缩放把条件数 $`q\ge1`$ 转为最小双边畸变 $`(q-1)/(q+1)`$。因此

```math
\max\!\left(\frac{2|z_m|}{1+z_m},
 \frac{\kappa_m^2/\kappa_t-1}{\kappa_m^2/\kappa_t+1}\right)
\le\eta_{m,t}^{\rm opt}
\le\frac{\kappa_m^2\kappa_t-1}{\kappa_m^2\kappa_t+1}.
```

当 $`t\ge2m`$ 而 $`m\to\infty`$，由显式 Gram 得 **$`\eta_{m,t}^{\rm opt}=4\,3^{-m}+O(3^{-2m})`$**，前导系数也确定。有限 $`t`$ 的夹逼并没有声称标量 $`R_O`$ 是精确最优。若还要求 trace-nonincreasing，则最佳的最坏输入保留质量在无限缓冲恰为 $`l_m^2/u_m^2`$（同样由条件数和标量可达）；有限宽度不能无损。

### 一个更强假设下的局域定量控制

若直接要求每个 Kraus 在两端好空间内输出新段 MPS 支撑，并要求保留两端各一个相邻站点的局部 MPS 拼接结构，那么对于固定外指标 $`a,d`$，令 $`F`$ 为内虚指标的 $`4\times4`$ 映射，$`M`$ 为最终两外暴露指标的线性映射。逐个相邻物理指标比较得到 $`F B_{ij}=B_{ij}M`$，其中 $`B_{ij}=A_i^T\otimes A_j`$。Pauli 矩阵可逆，取不同指标乘积及其逆，所生成的代数为完整 $`M_2\otimes M_2`$，所以 $`F=M`$ 都必须是同一个标量单位阵。脚本也直接构造 32 未知量的整数线性系统，精确秩 31。

该相邻格点方程的未加 Gram 权重的最小二乘残差还有简单精确谱：因为 $`\sum B_{ij}^\dagger B_{ij}=\sum B_{ij}B_{ij}^\dagger=I`$，消去 $`M`$ 得

```math
\min_M\sum_{ij}\Vert F B_{ij}-B_{ij}M\Vert_F^2
=\Vert F\Vert_F^2-\Vert(\mathcal E\otimes\mathcal E)(F)\Vert_F^2.
```

在标量、一条无迹腿、两条无迹腿的三部分分别权重为 0、8/9、80/81。因而任何非标量扰动在此局域兼容方程中至少暴露其无迹平方范数的 8/9。它是虚空间方程的精确残差，不将其直接等同于实际哈密顿量能量，也不将相邻格点的附加假设强加给上一节所有一般 CP 信道。

## 6. 对照原工作、失败经验与适用边界

- Affleck、Kennedy、Lieb、Tasaki, *Valence Bond Ground States in Isotropic Quantum Antiferromagnets*, [Commun. Math. Phys. 115, 477–528 (1988)](https://projecteuclid.org/journals/communications-in-mathematical-physics/volume-115/issue-3/Valence-bond-ground-states-in-isotropic-quantum-antiferromagnets/cmp/1104161001.pdf)，§2.1、式 (2.14)、Lemma 2.8、Theorem 2.7：开链核、转移重叠和周期/无限态的基本物理。这里没有重称这些结果为新成果。
- Rai、Kull、Emonts、Tura、Schuch、Baccari，[arXiv:2411.03680v3 §2.3](https://arxiv.org/html/2411.03680v3) 的原始 LTI 层次和能量归一对偶。本文具体辨认其 AKLT 零能面的结构，指出它如何影响确定性缝合。对已去掉零能面的有限数值程序、限制字典的收敛、所有可能的局域证书证明路线均不作 no-go。
- [Quantum4242, *Limits of LTI spectral-gap certification and completeness for injective matrix product state chains*](https://www.alphaxiv.org/abs/2612.lti-spectral-gap-injective-mps.pdf)，2026-12-09，§6 式 (20)–(26) 和 §8；原文保留迹畸变。Bowei Liu，[《Recovering the gap of a long spin ring from short intervals》固定提交版](https://github.com/boweiliu0428/open-problem-solutions/blob/bc712a486af4a4f6ddc7a3c8b3f050158600c00f/mchugh-058-spin-chains/report.pdf)，2026-12-10，pp.2–4：以两个端块重置形成新段，保留非完美质量，父哈密顿量情形已经给出 $`O(\log n/n)`$，一个固定块唯一乘积真空时用等距插入证明 $`O(1/n)`$。Yen-Ju Liao，[《Optimal Potts-Chain Redecompositions and a Convergence Rate for the Spectral-Gap Hierarchy of Rai et al.》](https://www.alphaxiv.org/abs/2612.potts-chain-spectral-gap-hierarchy.pdf)，2026-12-30，Theorem 1、§7–14：在较弱的核假设下主张 $`O(\sqrt{\log n/n})`$，兼有统一有限周期逆界与受限 MPS-face 等价。尚未独立复编译全部外部 Lean 工程。今日读完实际原文的结论与相关证明后，不能把任何上述速率当作本项目首创。[速率复核与显式 AKLT 常数](RATE_AUDIT.md) 保留为明确归属的复现。
- Landau、Streater，[On Birkhoff’s theorem for doubly stochastic completely positive maps of matrix algebras](https://doi.org/10.1016/0024-3795(93)90274-R)，1993：两维双随机信道的酉极点。Fuchs、van de Graaf，[arXiv:quant-ph/9712042v2](https://arxiv.org/abs/quant-ph/9712042)，1998/1999：迹距离与保真度的标准不等式。本文只使用这些已知工具。
- Cirac、Pérez-García、Schuch、Verstraete，[arXiv:1606.00608v4 §3.1–3.4](https://arxiv.org/abs/1606.00608) 给出零相关长度与 MPS 重整化固定点的等距性质。它与有限宽度 Gram 畸变的直觉相关，但研究对象不同：这里的映射必须保持任意真实 LTI 开链零能输入的整个中段，定量 no-go 由两个 LTI 零态的不同边缘和虚列的线性独立性得出。未查到相同的精确 LTI 零面/畸变公式，不作绝对优先权声明。

[sewing_obstruction.py](sewing_obstruction.py) · [整数与有理数核验数据](sewing_obstruction.json)：核验七个显式 Gram、六例直接物理偏迹、44 例迹距离及能量界、33 例有限缓冲质量矩阵夹逼、胶合线性系统秩及虚残差谱。另有 380 组速率证明的独立组合计数。解析证明负责一般 $`n,m,k,t`$，有限核验是对规范、标签与常数的反检验而非用有限样本代替证明。
