# 目标期刊官方 LaTeX 模板索引（已核验）

> **说明**：本机未安装本地 TeX Live / MiKTeX，后续写英文论文最省心的方案是直接将 `paper/draft_cep/` 上传到 **Overleaf** 在线编译（Overleaf 已原生预装 `elsarticle`、`els-cas-templates`、`iopart-num` 和 `sn-jnl`！），同时本目录已备好官方原始类文件与模板说明，离线/本地均可随时编译。

| 梯队 | 目标期刊 | 出版社 | 官方 LaTeX 模板类 | 本目录位置 / 官方直链 |
| :--- | :--- | :--- | :--- | :--- |
| **首投首选（二区）** | ***Control Engineering Practice*** | Elsevier | **`elsarticle.cls`** (`preprint`/`review`, 12pt) | `elsevier_elsarticle/` · [CTAN elsarticle](https://ctan.org/pkg/elsarticle) · [Elsevier LaTeX Guide](https://www.elsevier.com/locate/latex) |
| **同级次选（二区）** | ***ISA Transactions*** | Elsevier | **`elsarticle.cls`** 或 **`cas-sc.cls` / `cas-dc.cls`** | `elsevier_elsarticle/` & `elsevier_cas/` · [CTAN els-cas-templates](https://ctan.org/pkg/els-cas-templates) |
| **三区稳妥备选** | ***Journal of the Franklin Institute*** | Elsevier | **`elsarticle.cls`** (`preprint`/`review`, 12pt) | `elsevier_elsarticle/`（与 CEP 共用同一套 Elsevier 模板，零改造成本！） |
| **三区稳妥备选** | ***Measurement Science and Technology*** | IOP Publishing | **`iopart.cls`** + **`iopart-num.bst`** *(官方允许使用标准 `article` 或 `iopart`)* | `iop_mst/` · [IOP Guidelines](https://publishingsupport.iopscience.iop.org/author-guidelines-for-conference-proceedings/) · [CTAN iopart-num](https://ctan.org/pkg/iopart-num) |
| **四区无预警保底** | ***Journal of Intelligent & Robotic Systems (JINT)*** | Springer Nature | **`sn-jnl.cls`** (`sn-mathphys-num`) | `springer_sn_jnl/` · [Springer LaTeX Support](https://www.springernature.com/gp/authors/campaigns/latex-author-support) · [Overleaf Official Template](https://www.overleaf.com/latex/templates/springer-nature-latex-template/wqcvStkkfczv) |

---

## 为什么这套选刊梯队在排版上极其省事？
- **前三本首选/备选期刊（*CEP*、*ISA Transactions*、*Journal of the Franklin Institute*）全部属于 Elsevier**，共用一套 **`elsarticle`** 模板和 **`elsarticle-num.bst`** 参考文献样式，以及完全一致的 **Elsevier 双栏 `7.48 inch` 矢量图规范**（我们的 `Fig. 1–5` 已按该标准导出 PDF/SVG）！
- 这意味着：**只要用 `paper/draft_cep/main.tex` 写完初稿，在 *CEP* ↔ *ISA* ↔ *JFI* 之间切换几乎只需改一行 `\journal{...}`！**
