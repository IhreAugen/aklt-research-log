# 对已有 LTI 收敛率的 AKLT 专项复核：明确常数，而非新速率

2027-01-01 · Dot 独立复算。Bowei Liu 2026-12-10 已在较强开链核假设下给出 $`O(\log n/n)`$，故本节**归为对已有结果的专项推导与常数复核**。不是重新宣称解决一般完备性问题。本项目真正的附加结构结果是 [有限宽度缝合障碍](SEWING_OBSTRUCTION.md)。

模型、$`V_j,W_j,G_j,l_j,u_j`$ 与 $`d_*=3500357/10^7`$ 同前。设无限 AKLT 真空态为 $`\omega`$，局域变分能隙

```math
g=\inf_{A:\,v(A)>0}\frac{\sum_i\omega(A^\dagger h_i A)}{v(A)},\qquad
v(A)=\omega(A^\dagger A)-|\omega(A)|^2 .
```

原 [无限链严格下界](../../proof/LOCAL_TO_GLOBAL.md) 给 $`g\ge d_*`$；仅取一个中心化单站点算符（至多两条键作用，且 $`0\preceq h\preceq I`$）即有 $`g\le2`$。记 $`\gamma_n^{c,e}`$ 为 Rai 等的原始不受限两种 LTI 层次：局域二次项的最远距离分别 $`n-3,n-2`$，$`\rho\succeq0,\mathrm{Tr}_1\rho=\mathrm{Tr}_n\rho,\mathrm{Tr}\rho h_1=1`$。每个 $`n`$ 的 dual 在单位阵正比例处严格可行；primal 可取 $`\delta=-1`$、局域修正 $`Y=h_1`$，因为 $`h_i^2=h_i`$、$`\{h_1,h_2\}\succeq-h_1-h_2`$、远处各项正。由有限维强对偶，两原问题最优值等于相应 dual 下确界。此处**不固定 $`\mathrm{tr}\rho`$**。

## 1. 任意有限层的显式相对误差界

对整数 $`m\ge6`$、$`n\ge2m+3`$，保留中间 $`k=n-2m`$ 个站点，设 $`L=k-1`$。以下证明给出

```math
\gamma_n^{c,e}\ge
\frac{g(l_m/u_m)^2 L-6-20m/d_*}{L+4m/d_*}.
```

因此，利用 $`2\ge g`$、$`\gamma_n^{c,e}\le g`$，

```math
0\le g-\gamma_n^{c,e}
\le g\bigl(1-(l_m/u_m)^2\bigr)+\frac{6+28m/d_*}{n-2m-1}.
```

取 $`m=\max(6,1+\lceil\log_3 n\rceil)`$，在 $`n\ge2m+3`$ 时 $`1-(l_m/u_m)^2\le4\cdot3^{1-m}\le4/n`$，于是显式上式为 $`O(\log n/n)`$。这是**相对于真实能隙的误差估计**，但常数保守、八格点时不提供新数值证书；绝不把它写成现有下界的改进。

## 2. 重置新段与质量比较

这一构造使用 Liu（2026-12-10）pp.2–4 的端点重置机制在 AKLT 双随机规范下的写法：将两端长 $`m`$ 的物理块的 MPS 空间先换到虚指标，然后用完整 $`t`$ 格点 MPS 段代替（允许 $`t\to\infty`$），中间不动。在好空间 $`P=P_m^L P_m^R`$ 上令四个 Kraus $`K_{a,d}`$ 分别读取外虚指标 $`(a,d)`$ 并把内指标 $`(c,b)`$ 换成 $`W_t|c,b\rangle`$。在正交补使用互相正交的环境标记读取整个旧端块，制备固定归一化 $`t`$ 格点 MPS 段。所得 CP 映射每条分支均消灭新段内部哈密顿量，且质量矩阵 $`M=\sum_\nu K_\nu^\dagger K_\nu`$ 满足

```math
a_{mt} I\preceq M\preceq b_{mt} I,\quad
a_{mt}=\min(1,l_t/u_m^2),\quad b_{mt}=\max(1,u_t/l_m^2).
```

这是 [有限宽度缝合障碍](SEWING_OBSTRUCTION.md) §5 的明确定义的精确真空保持 CP 重置；有限宽度一般**不能**用迹保持信道来替换。

设 $`P_{\rm end}`$ 为输入前后各 $`m+1`$ 个站点的两个 MPS 核投影乘积（两窗不交叠）。若输入位于该空间，好分支在两侧相邻物理格点与新段上的系数，恰为矩阵乘积 $`A_{s_R} A_{w_1}\cdots A_{w_t} A_{s_L}`$，外标量已被读出。故两条新连接键之和 $`D`$（正、范数至多 2）满足 $`D K_\nu P_{\rm end}=0`$；补分支本来就消灭该空间。用已核验的开链 gap，

```math
I-P_{\rm end}\preceq
\frac{H_{\rm end}}{d_*},\qquad
H_{\rm end}=\sum_{i=1}^m h_i+\sum_{i=n-m}^{n-1}h_i .
```

因为每个长 $`m+1\ge7`$ 的开链窗口完整核已知，谱隙至少 $`d_*`$，两个窗口投影对易。这一步让开链 gap 直接提供相对缺陷质量，不需要引用一般非定量的比较引理。令 $`D^*=\sum K_\nu^\dagger D K_\nu`$，$`\sigma=\sum K_\nu\rho K_\nu^\dagger`$，则

```math
0\preceq D^*\preceq\frac{2b_{mt}}{d_*}H_{\rm end},\qquad
\mathrm{tr}\sigma D^2\le\frac{8b_{mt}m}{d_*}.
```

后式使用 $`D^2\preceq2D`$ 和 $`\mathrm{tr}\rho H_{\rm end}=2m`$。没有在这里用 $`\mathrm{tr}\rho`$。

## 3. 二次矩的关键是分离远近交叉，而非整体 Cauchy–Schwarz

写内部保留段的 $`L`$ 条键之和为 $`C`$；所有 Krylov/矩条件在本节保持原始 LTI。记 $`e_j=\mathrm{tr}\rho\{h_1,h_{1+j}\}`$，$`e_0=\mathrm{tr}\rho h_1^2=1`$，目标 $`F=1+\sum_{j\le n-3\ \text{或}\ n-2}e_j`$。$`e_1\ge-2`$，$`j\ge2`$ 的 $`e_j\ge0`$，因此

```math
\mathrm{tr}\rho C=L,\qquad
\mathrm{tr}\rho C^2\le L F+2,\qquad
\sum_{j\ge2\ \text{retained}} e_j\le F+1.
```

这里 $`C`$ 的平方只有中间的键，所有距离都在截断内。由于 $`C`$ 与端点映射 intertwine，$`\mathrm{tr}\sigma H\ge a_{mt} L`$，$`\mathrm{tr}\sigma C^2\le b_{mt}(LF+2)`$；新段内部每键都消灭各输出分支，所以 $`\mathrm{tr}\sigma H^2=\mathrm{tr}\sigma(C+D)^2`$。

令 $`C_{\rm far}=\sum_{i=m+2}^{n-m-2}h_i`$，它与两个输入端窗口不交叠；$`C_{\rm near}=C-C_{\rm far}`$ 为两条邻近键（若中段恰三站点，就是其两键）。对于任意远处 $`h_i`$，其与端点映射、$`D`$ 及比较窗口不交叠。于是

```math
\mathrm{tr}\sigma\{C_{\rm far},D\}
\le\frac{4b_{mt}}{d_*}\sum_{i\,\mathrm{far},\,j\,\mathrm{end}}
\mathrm{tr}\rho h_i h_j
\le\frac{4b_{mt}m}{d_*}(F+1).
```

第二步是刘文定量证明的核心：对每个端键 $`j`$，所有中部远键在同一侧，距离不重复且至少 2，因此和不超过 $`(F+1)/2`$。共有 $`2m`$ 个端键。对两个近键，$`C_{\rm near}^2\preceq2C_{\rm near}`$，故 $`\mathrm{tr}\sigma C_{\rm near}^2\le4b_{mt}`$；不必假定近键与 $`D`$ 对易，只用 $`\{C_{\rm near},D\}\preceq C_{\rm near}^2+D^2`$。综合：

```math
\mathrm{tr}\sigma H^2\le b_{mt}\left[
 (L+4m/d_*)F+6+20m/d_*\right].
```

若只在全体 $`C,D`$ 上作一次 Cauchy–Schwarz，比值误差会退化成平方根阶；区分远处键的 LTI 矩和与邻近键的正性不等式才恢复线性边界代价。

## 4. 极限顺序与范围

固定 $`n,m,\rho`$，先让新段长度 $`t`$ 无限增长。每个输出分支（再分解输入正矩阵的有限列）具有 $`\sum_{b,c}f_{bc}\otimes V_t|c,b\rangle`$ 的形式，$`f_{bc}`$ 与 $`t`$ 无关。补分支可选归一化固定虚列的 $`V_t`$，其额外标量随 $`t`$ 收敛。由 $`V_k`$ 注入，这个有限分支族可写成某个只作用在中段的算符乘以原 trace-MPS 环真空，或允许把被读取的端点数据并入其固定系数；事实上 $`f`$ 是 $`k`$ 段上的列，独立于 $`t`$。所有作用中的哈密顿量矩都在该支撑及一个格点的 collar 上，随 $`t\to\infty`$ 收敛到无限态局域矩。这也可直接用已知唯一周期真空与紧致性论证（[Quantum4242 §5–6.3](https://www.alphaxiv.org/abs/2612.lti-spectral-gap-injective-mps.pdf)）。对任意固定局域向量，中心化及 Cauchy–Schwarz 给 $`E_2\ge gE`$（该文式 (16)）；对有限分支求和亦然。于是

```math
g\,u_m^{-2}L\le l_m^{-2}\left[(L+4m/d_*)F+6+20m/d_*\right].
```

取所有可行 $`\rho`$ 的下确界就是 §1 的明确式。不需要在 $`n`$ 变化时一致控制局域算符范数：对每个固定输入先作缓冲极限。另一方面，原局域证书对足够长周期链求和给 $`\gamma_n\le\liminf \Delta_N`$；对任意中心化局域激发和唯一周期零态，其瑞利比的极限是 $`E/v`$，故 $`\limsup\Delta_N\le g`$。配合上述下界可复现二者共同收敛。此段没有依赖外部一般定理的 Lean 验证状态，直接使用 AKLT 的已知核和基本 MPS 结构。

进一步的反检验：如果直接要求端点替换为迹保持信道，就会撞上 [真实 LTI 零能面 no-go](SEWING_OBSTRUCTION.md)；若允许消去完整零能面或操作中间区域，仍有其它可能性。本节只复现 unrestricted 层次，不证明 Rai Appendix D 额外受限字典的速率。已有 Liu 文明确覆盖开链核匹配情形，Liao 文对较弱假设给平方根阶；不得将我们的更保守显式常数称作文献优越性。详见 [完整文献校准](LITERATURE_LTI_COMPLETENESS.md)。

[精确有限核验](sewing_obstruction.py) 的 380 个 $`(n,m)`$ 组合独立检查支持/距离计数，另有完全整数的标准 transfer 与 Gram 测试。有效率的解析证明与数值收敛的实际速度不是一回事。
