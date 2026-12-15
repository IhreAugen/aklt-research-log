# 八格点局域证书怎样给物理能隙下界

## 局域算符和归一化

每条键是 spin-2 投影 $`h_i=P^{(2)}_{i,i+1}`$。在 Zeeman 基底 $`(+1,0,-1)`$，令 $`S=\mathbf S_i\cdot\mathbf S_{i+1}`$，则 $`h_i=(S^2+3S+2I)/6`$。在八个格点上（键编号 0–6），令

```math
P=\frac{h_0+h_6}{2},\qquad
q(\delta)=(1-\delta)P+
\frac12\sum_{e\in\{0,6\}}\sum_{\substack{0\le j\le6\\j\ne e}}
\{h_e,h_j\} + I\otimes Y-Y\otimes I.
```

$`Y`$ 是七格点算符。第一项为固定算符 $`Z_7`$ 乘以 $`1+c_0`$；余项按证书里的字典排列，每项为 $`c_w`$ 乘以字 $`w`$ 的 Hermitian 部分与空间反射之差。取 $`(h_{w_1}\cdots h_{w_k}+h_{w_k}\cdots h_{w_1})/2`$ 作为 Hermitian 部分。纯投影字和其反射都杀掉七格点开链无挫折空间；对 $`Z_7`$ 也做了同样检查。

## 无浮点判定的局域验证

1. [结构脚本](../scripts/verify_z7.py) 用整数检查 $`Z_7`$ Hermitian、与 $`S^z`$ 及总升降算符对易，并杀掉四个精确 MPS 边界向量。逐键自旋 2 约束的模 101 秩为 2183，给有理秩下界；四个独立的无挫折向量提供互补上界，所以它们张成完整的七格点开链核。
2. [主脚本](../scripts/verify_primal.py) 在完整八格点的 $`M=0`$ 空间重建 $`q`$，共 1,107 维。两个显式整数 MPS 向量组成 $`G`$，严格检查 $`qG=0`$，并构造正交投影 $`P_G=G(G^{\mathsf T}G)^{-1}G^{\mathsf T}`$。任何八格点无挫折向量的 $`M=0`$ 部分都在此核：把每条内键代入，七点子窗口上的 $`Y`$ 无贡献。
3. 设 $`\widetilde q=q+P_G/100`$，证书给出整数矩阵 $`L`$ 及分母 $`d_L`$。计算严格残差 $`R=\widetilde q-\tau I-LL^{\mathsf T}/d_L^2`$ 的最大绝对行和。对当前证书，$`\tau=3.2\times10^{-10}`$，行和约 $`8.265\times10^{-11}`$，精确差为正（约 $`2.374\times10^{-10}`$）。对称矩阵的算符范数不大于这个行和，故 $`\widetilde q\succeq\mu I`$，其中 $`\mu=\tau-\|R\|_\infty>0`$。
4. 去掉核上的 lift：$`q`$ 在 $`G`$ 上为零，在其正交补至少为 $`\mu`$。由于 $`P`$ 在该核上为零且 $`0\preceq P\preceq I`$，可推出 $`q\succeq\mu P`$。所有算符是 SU(2) 不变量；八个整数自旋组成的每个 irrep 都有权重零，因此此不等式在整个局域空间成立。

## 周期链

考虑 $`N\ge13`$。在所有八格点窗口平移求和，七格点校正逐项相消；每对较近（较短循环距离 1 至 6）的键，共在端点平均中获得两次半权重。对同一无序键对最多一条有向前向距离不超过 6；$`N=12`$ 的对径情况不满足这一点。其余键对互不重叠，因此 $`\{h_i,h_j\}=2h_ih_j\succeq0`$。换用 $`\sum_iq_i\succeq\mu H`$，可得

```math
H_N^2-(\delta+\mu)H_N\succeq0 .
```

周期 AKLT MPS 给零基态，所以每个正谱点能量至少为 $`\delta+\mu>\delta`$。

## 双向无限链

在双向无挫折态的 GNS 表示中令 $`\Omega`$ 为真空，$`H`$ 为动力学生成元、$`H\Omega=0`$。对局域向量 $`\xi=A\Omega`$，有 $`H\xi=\sum_i h_i\xi`$；远处的 $`h_i`$ 和 $`Y_i`$ 都杀掉 $`\Omega`$，并与 $`A`$ 对易，因而参与期望值的项只有有限个。于是同一计数在二次型上给出 $`\|H\xi\|^2-(\delta+\mu)\langle\xi,H\xi\rangle\ge0`$。有限作用范围保证局域向量是 $`H`$ 的图范数核：反复对易每次最多向两侧各增一个站点，算符范数的阶乘型上界给解析向量；稠密不变的解析向量空间是本质自伴核。二次型不等式由图范数连续性拓展到 $`\mathrm{Dom}(H)`$，再用谱定理排除开区间 $`(0,\delta+\mu)`$。

核中任一单位向量对每条 $`h_i`$ 的期望为零，因为在局域核上 $`\langle H\rangle\ge\langle h_i\rangle\ge0`$ 并可延拓。因此该向量诱导同一个双向无挫折态。这个态的唯一性依赖 [AKLT 原论文，定理 2.7](https://projecteuclid.org/journals/communications-in-mathematical-physics/volume-115/issue-3/Valence-bond-ground-states-in-isotropic-quantum-antiferromagnets/cmp/1104161001.pdf)。它在态空间中也是纯态：任何凸分解中的分量也必须逐键无挫折。其 GNS 表示不可约，诱导同一态的单位向量仅差相位，因此零点简单。全程不取周期链极限。

**开边界：** 此处的体证明不直接处理端项；[独立的七格点端项证书](OPEN_BOUNDARIES.md)补齐有限开链和无挫折半无限链，并保留相同严格下界。
