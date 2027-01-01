# 20 篇 Test 论文的相似检索抽查

## 1. 学科命中与研究问题相关性

在同一组 20 篇查询上，SciBERT-PCA256 的 100 条近邻均与查询共享至少一个学科标签，Sparse TF-IDF 有 89 条。两种方法在同一查询下共同返回的论文合计只有 **7 条**，其中 15 个查询的两份 Top-5 完全不重合。学科命中率衡量的是候选论文落在哪些学科，无法单独回答它们是否研究了同一个数学问题。

数据来自 [retrieval_spotcheck_20.json](../outputs/summary/retrieval_spotcheck_20.json)。按文件原序逐条核对 `retrieved` 和 `retrieved_tfidf`。Test 样本覆盖 12 个主类，先每类取一篇，再从其中 8 类各取第二篇。每篇各取 5 条 Train 或 Val 近邻，每种方法的分母均为 100，按查询与近邻组成的配对计数。

| 检索方法 | 标签命中（有交集） | 主类命中 | 跨类（无交集） | 主类不同但有共同标签 | 标签集合完全一致 |
| --- | ---: | ---: | ---: | ---: | ---: |
| SciBERT-PCA256 | 100/100（100%） | 89/100（89%） | 0 | 11 | 84/100（84%） |
| Sparse TF-IDF | 89/100（89%） | 80/100（80%） | 11 | 9 | 68/100（68%） |

`label_match` 表示两组 `labels` 的交集非空，`primary_match` 表示 `primary` 相等。按这两个定义重算的 200 对结果与文件中的布尔值逐项一致。表中另列集合完全一致率，忽略标签排列顺序。若只按主类不同计数，两种方法分别为 11 和 20 条。第 3 个查询最能说明区别，SciBERT 返回的五篇主类均为 `math.NT`，查询主类为 `math.AG`，但六篇都同时标有这两个学科。

SciBERT 有 17 个查询的五条近邻全部同主类，其余三个为第 3、10、17 例。TF-IDF 的 11 条跨类结果集中在第 5、6、7、9、16、19 例，分别有 2、1、1、2、3、2 条。词面匹配也能保留关键限定词。例如第 1 例两种方法的主类和标签均为五中五，TF-IDF 前五个题名中却有三个直接出现 `stress concentration`，SciBERT 前五个题名中没有一个出现这一短语。第 17 例中，TF-IDF 的五条近邻全部同主类，SciBERT 仅有一条。

以上差异仅描述这 20 篇分层样本。两套表示的余弦相似度分布不同，不能按分值大小直接比较模型优劣，也不能把抽查比例外推为全量 Test 的检索精度。

## 2. 全部查询与 Top-5 命中数

每个单元格的两个数字依次表示 **主类命中数 / 标签交集命中数**，各自满分为 5。学科代码与标签顺序沿用原文件，主题根据题名概括。

| # | arxiv_id | primary | labels | SciBERT 主类 / 标签 | TF-IDF 主类 / 标签 | 数学主题 |
| ---: | --- | --- | --- | :---: | :---: | --- |
| 1 | 2411.16413 | math.AP | math.AP | 5 / 5 | 5 / 5 | Navier–Stokes 流中相邻刚性粒子间的应力集中 |
| 2 | 2411.01467 | math.PR | math.PR | 5 / 5 | 5 / 5 | 二维临界 FK-Ising 模型连接概率的共形协变性 |
| 3 | 2410.05110 | math.AG | math.AG, math.NT | 0 / 5 | 2 / 5 | GU(2,n−2) 型志村簇的超奇异轨迹 |
| 4 | 2404.08464 | math.NA | math.NA | 5 / 5 | 5 / 5 | 三维波动方程的稳定解耦完美匹配层与节点间断 Galerkin 法 |
| 5 | 2405.08734 | math.CO | math.CO | 5 / 5 | 3 / 3 | 矩阵环所关联正则图的独立数 |
| 6 | 2412.00712 | math.GR | math.GR | 5 / 5 | 4 / 4 | 单侧 S 运算系统与 Frobenius 定理的无特征标证明 |
| 7 | 2410.05704 | math.NT | math.NT | 5 / 5 | 4 / 4 | 二次模数下特征标的大筛不等式 |
| 8 | 2406.05730 | math.DS | math.DS | 5 / 5 | 5 / 5 | Lorenz 方程与八字结 |
| 9 | 2405.20182 | math.OC | math.OC, math.NA | 5 / 5 | 3 / 3 | 基于随机极大值原理的数据驱动反馈控制算法的收敛性 |
| 10 | 2410.22027 | math.DG | math.DG, math.AG | 3 / 5 | 4 / 5 | 超凯勒流形上的 T 对偶膜 |
| 11 | 2404.09938 | math.ST | math.ST | 5 / 5 | 5 / 5 | 基于多重最大方差差异的多个函数型变量同质性检验 |
| 12 | 2404.18107 | math.FA | math.FA | 5 / 5 | 5 / 5 | 从 Lorentz 空间到 Orlicz 空间的复合算子有界性 |
| 13 | 2402.08153 | math.AG | math.AG | 5 / 5 | 5 / 5 | 正特征曲面上的 Steenbrink 型消没 |
| 14 | 2408.09862 | math.AP | math.AP | 5 / 5 | 4 / 5 | 非线性薛定谔方程呼吸子解的不存在性 |
| 15 | 2403.14779 | math.GR | math.GR | 5 / 5 | 5 / 5 | 双侧可序群的自由积 |
| 16 | 2405.00529 | math.NA | math.NA | 5 / 5 | 1 / 2 | 求解 Gelfand–Levitan–Marchenko 方程的高阶块 Toeplitz 内加边法 |
| 17 | 2405.18225 | math.NT | math.NT | 1 / 5 | 5 / 5 | 实用集与 A-实用数（practical sets 与 A-practical numbers） |
| 18 | 2409.15667 | math.CO | math.CO, math.DG | 5 / 5 | 3 / 5 | Ricci 曲率公式与达到 Bonnet–Myers 界的非正则图 |
| 19 | 2405.20463 | math.DS | math.DS | 5 / 5 | 2 / 3 | 有限型移位的稳定化自同构群之间的同构与 hyperspatiality |
| 20 | 2410.06411 | math.DG | math.DG | 5 / 5 | 5 / 5 | 复 Hermitian 流形的和乐群与 Ricci 曲率 |

## 3. 同学科但研究问题不同的三个案例

下面四例均按检索原序给出名次。查询没有 `score` 字段，故只列近邻的原始分数。题名可用于区分研究对象、运算与待证性质。文件未给出摘要、特征贡献或注意力权重，因此对相似度来源的解释均为基于题名的推测。

### 3.1 狭缝中的应力集中与热弹性板的渐近轮廓

- 查询（第 1 篇）

  arxiv_id `2411.16413` · title `Stress concentration between two adjacent rigid particles in Navier-Stokes flow` · primary `math.AP` · labels `["math.AP"]`
- SciBERT-PCA256 第 1 名

  arxiv_id `2207.01757` · title `A note on asymptotic profiles for the thermoelastic plate system` · primary `math.AP` · labels `["math.AP"]` · score `0.9932076930999756`

查询把位置限定在 Navier–Stokes 流中两个相邻刚性粒子之间，关心应力在局部区域的集中。首位近邻研究热弹性板系统的渐近轮廓。两者都涉及连续介质的偏微分方程，学科层面的相似性可能使其嵌入方向接近。但题名中的介质、几何条件与待分析量均已改变。即使相似度超过 0.99，这条结果对寻找粒子间应力集中估计的读者仍然偏题。

### 3.2 双侧可序群的自由积与自由群直积的自同态

- 查询（第 15 篇）

  arxiv_id `2403.14779` · title `Free products of bi-orderable groups` · primary `math.GR` · labels `["math.GR"]`
- SciBERT-PCA256 第 1 名

  arxiv_id `2012.03635` · title `On endomorphisms of the direct product of two free groups` · primary `math.GR` · labels `["math.GR"]` · score `0.9745227694511414`

两题都涉及群、自由性与积，但 `Free products` 和 `direct product of two free groups` 中的修饰关系决定了不同的数学对象。查询中的 `free` 修饰积，因子具有双侧可序性。近邻中的 `free` 修饰群，研究对象是两个自由群的直积及其自同态。直积中来自不同因子的元素彼此交换，自由积一般不附加这种交换关系。共享的群论语境和词汇可能带来高相似度，但未能区分群的构造方式与所研究的结构。

### 3.3 函数型变量的同质性检验与独立性检验

- 查询（第 11 篇）

  arxiv_id `2404.09938` · title `Testing for homogeneity of several functional variables via multiple maximum variance discrepancy` · primary `math.ST` · labels `["math.ST"]`
- Sparse TF-IDF 第 2 名

  arxiv_id `2211.05731` · title `An independence test for functional variables based on kernel normalized cross-covariance operator` · primary `math.ST` · labels `["math.ST"]` · score `0.19489280879497528`

两个题名都明确包含 `functional variables`，且都属于假设检验，稀疏表示可能因此给出较高排名。查询考察多个变量的分布是否相同，近邻考察联合分布是否分解为边缘分布的乘积。取两个相同的非退化随机函数，它们同分布却不独立。反过来，独立抽取的随机函数可以有不同的分布。两项检验的原假设互不蕴含，不能仅凭共同的数据类型选择检验方法。

## 4. 跨类案例：方程的数值解法与块 Toeplitz 矩阵的乘法性质

- 查询（第 16 篇）

  arxiv_id `2405.00529` · title `High-Order Block Toeplitz Inner-Bordering method for solving the Gelfand-Levitan-Marchenko equation` · primary `math.NA` · labels `["math.NA"]`
- Sparse TF-IDF 第 1 名

  arxiv_id `2103.14827` · title `Block Toeplitz Matrices: Multiplicative Properties` · primary `math.FA` · labels `["math.FA"]` · score `0.14443257451057434`

查询以求解 Gelfand–Levitan–Marchenko 方程为目标，块 Toeplitz 结构服务于高阶数值方法。近邻把块 Toeplitz 矩阵本身作为研究对象，考察乘法性质。两题共享连续短语 `Block Toeplitz`，这一专门术语可能使词项向量接近。首位结果的题名未涉及目标方程或内加边法，且两组学科标签无交集。若检索意图是查找该方程的数值求解方案，这条近邻最多提供相关矩阵结构的背景。

## 5. 对检索评价的启示

报告中可将学科命中和问题相关性分开呈现。前者用标签交集与主类命中统计，后者逐对检查研究对象、约束条件与目标性质。例如第 15 例需保留“自由积”和“直积”的区别，第 11 例需核对检验的原假设。这里选出的四例说明指标可能遗漏的差异，不能用四例在 200 条结果中所占的比例估计偏题率。
