# 研究报告：OpenAlex 文献类型识别与分类相关文献

> 检索数据源：OpenAlex（经关键词检索核实）
> 报告生成说明：所有论文标题、年份、引用量、DOI 均来自 OpenAlex 真实返回数据。

---

## 一、研究背景

在文献计量学中，**文献/出版物类型（document/publication type）的判定**直接影响科研评价、大学排名等决策。然而各大学术数据库采用**不同的策展策略与分类体系（taxonomy）**，导致同一文献在不同库中类型标注不一致。OpenAlex 作为 2022 年推出的开放学术基础设施，其文献类型元数据质量成为研究焦点。以下三篇文献构成这一脉络的核心。

---

## 二、核心文献详解

### 文献 1（用户阅读的原文）

**Haupka, N. (2026).** *Presenting a classifier to improve the identification of research journal publications in OpenAlex.* **Scientometrics.**

- **DOI**: https://doi.org/10.1007/s11192-025-05524-7
- **引用量**: 11
- **核心内容**: 提出一个**文献类型分类器（document type classifier）**，基于**开放元数据**，目的是优化 OpenAlex 中**研究型（research）与非研究型（non-research）期刊出版物**的区分。该分类器能够在一批已分类的文章集合中，识别出**非研究性或编辑类内容（editorial content）**。
- **意义**: 直接针对 OpenAlex 文献类型标注的准确性痛点，提供可复用的分类工具。

---

### 文献 2（同作者团队，引用量最高，最值得关注）

**Haupka, N., Culbert, J. H., & Schniedermann, A. (2026).** *Analysis of the publication and document types in OpenAlex, Web of Science, Scopus, PubMed and Semantic Scholar.* **Quantitative Science Studies.**

- **DOI**: https://doi.org/10.1162/qss.a.406
- **引用量**: 70（本组文献中最高）
- **核心内容**: 系统分析并比较 **OpenAlex、Web of Science、Scopus、PubMed、Semantic Scholar** 五大数据库中**出版物与文献类型的分配情况**。指出各库在文献分类时采用**不同的策展策略与分类体系**，导致类型标注存在差异。
- **与文献 1 的关系**: **同一第一作者（Nick Haupka）**，主题同属"文献类型识别与分类"脉络。文献 2 是**跨数据库的宏观比较分析**，文献 1 是**面向 OpenAlex 的分类器工具**——两者互补，文献 2 可视为该方向的**问题诊断与背景**，文献 1 是**解决方案**。
- **补充信息**: 该文有公开的同行评审记录（Publons），包括作者回复（DOI: https://doi.org/10.1162/qss.a.406/v2/response1，引用量 8）及审稿意见，说明其经过严格同行评审。

---

### 文献 3（相邻主题：研究实体覆盖度）

**Delgado-Quirós, L., & Ortega, J. L. (2025).** *Research entity information and coverage in eight free access scholarly databases.* **Online Information Review.**

- **DOI**: https://doi.org/10.1108/oir-03-2024-0131
- **引用量**: 7
- **核心内容**: 评估**八个新型免费学术数据库**中**研究实体（作者、机构、发表场所 venue、学科）**的**覆盖度与信息质量**。方法上采用**超过 11.5 万条 Crossref 随机样本**的 DOI 记录进行评测。
- **与文献 1、2 的关系**: 主题相邻但侧重不同——文献 1、2 聚焦**文献类型（document type）**，本文聚焦**研究实体（authors/organizations/venues/disciplines）的覆盖与质量**。可作为"OpenAlex 等开放数据库元数据质量"大方向的补充参考。

---

## 三、三篇文献对比一览

| 维度 | 文献 1（Haupka 2026, Scientometrics） | 文献 2（Haupka 等 2026, QSS） | 文献 3（Delgado-Quirós & Ortega 2025） |
|---|---|---|---|
| 第一作者 | Nick Haupka | Nick Haupka | Lorena Delgado-Quirós |
| 年份 | 2026 | 2026 | 2025 |
| 引用量 | 11 | **70** | 7 |
| 聚焦对象 | 文献类型分类器（研究 vs 非研究） | 五大库文献类型比较 | 八库研究实体覆盖度 |
| 方法 | 基于开放元数据的分类器 | 跨库比较分析 | 11.5 万 Crossref 样本评测 |
| 与问题相关度 | ★★★（原文） | ★★★（同作者后续/并行） | ★★（相邻主题） |

---

## 四、关键结论

1. **Haupka 团队是该细分方向的核心力量**: 文献 1 与文献 2 同属 Nick Haupka 主导，构成"问题诊断（跨库类型差异）→ 解决方案（分类器）"的完整脉络。
2. **文献 2 引用量（70）远高于文献 1（11）**，是该方向目前**最受关注的成果**，建议作为理解"OpenAlex 文献类型识别"全局背景的首选阅读。
3. **未发现其他独立团队专门"改进 Haupka 分类器"的后续论文**——该细分主题目前高度集中于 Haupka 团队。
4. **工具能力边界（如实说明）**: 本次检索所用 OpenAlex 工具为关键词检索接口，**无法直接拉取某篇论文的完整被引文献列表（cited-by list）**。若需完整被引清单，建议在 OpenAlex 官网该论文页面查看 "Cited by"，或使用 OpenAlex API 的 `cited_by_api_url` 字段。

---

## 五、参考文献（真实 DOI）

1. Haupka, N. (2026). Presenting a classifier to improve the identification of research journal publications in OpenAlex. *Scientometrics*. https://doi.org/10.1007/s11192-025-05524-7
2. Haupka, N., Culbert, J. H., & Schniedermann, A. (2026). Analysis of the publication and document types in OpenAlex, Web of Science, Scopus, PubMed and Semantic Scholar. *Quantitative Science Studies*. https://doi.org/10.1162/qss.a.406
3. Delgado-Quirós, L., & Ortega, J. L. (2025). Research entity information and coverage in eight free access scholarly databases. *Online Information Review*. https://doi.org/10.1108/oir-03-2024-0131
