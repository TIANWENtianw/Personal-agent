# 检索与记忆三档消融

运行时间 2026-12-10T16:46:27。每档使用相同语料、新建临时数据库和本地检索。
知识用例 25 条，记忆用例 8 条。

| 指标 | fts | fts_relaxed | hybrid | Δ(fts_relaxed - fts) | Δ(hybrid - fts_relaxed) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 知识库 · Recall@1 | 24.0% | 96.0% | 84.0% | +72.0 pp | -12.0 pp |
| 知识库 · Recall@5 | 24.0% | 96.0% | 96.0% | +72.0 pp | +0.0 pp |
| 知识库 · MRR | 0.240 | 0.960 | 0.900 | +0.720 | -0.060 |
| 知识库 · 平均延迟（ms） | 9.97 | 10.41 | 10.55 | +0.44 | +0.14 |
| `exact_keyword` · Recall@1 | 100.0% | 100.0% | 100.0% | +0.0 pp | +0.0 pp |
| `exact_keyword` · Recall@5 | 100.0% | 100.0% | 100.0% | +0.0 pp | +0.0 pp |
| `exact_keyword` · MRR | 1.000 | 1.000 | 1.000 | +0.000 | +0.000 |
| `exact_keyword` · 平均延迟（ms） | 10.01 | 10.88 | 12.61 | +0.87 | +1.73 |
| `natural_language` · Recall@1 | 0.0% | 100.0% | 100.0% | +100.0 pp | +0.0 pp |
| `natural_language` · Recall@5 | 0.0% | 100.0% | 100.0% | +100.0 pp | +0.0 pp |
| `natural_language` · MRR | 0.000 | 1.000 | 1.000 | +1.000 | +0.000 |
| `natural_language` · 平均延迟（ms） | 10.39 | 10.69 | 10.35 | +0.30 | -0.34 |
| `partial_fuzzy` · Recall@1 | 0.0% | 100.0% | 83.3% | +100.0 pp | -16.7 pp |
| `partial_fuzzy` · Recall@5 | 0.0% | 100.0% | 100.0% | +100.0 pp | +0.0 pp |
| `partial_fuzzy` · MRR | 0.000 | 1.000 | 0.917 | +1.000 | -0.083 |
| `partial_fuzzy` · 平均延迟（ms） | 9.84 | 10.20 | 9.63 | +0.36 | -0.57 |
| `subword_paraphrase` · Recall@1 | 0.0% | 80.0% | 40.0% | +80.0 pp | -40.0 pp |
| `subword_paraphrase` · Recall@5 | 0.0% | 80.0% | 80.0% | +80.0 pp | +0.0 pp |
| `subword_paraphrase` · MRR | 0.000 | 0.800 | 0.600 | +0.800 | -0.200 |
| `subword_paraphrase` · 平均延迟（ms） | 9.41 | 9.64 | 9.51 | +0.23 | -0.13 |
| 记忆 · Query Recall@5 | 0.0% | 100.0% | 100.0% | +100.0 pp | +0.0 pp |
| 记忆 · Top-8 注入命中 | 62.5% | 100.0% | 100.0% | +37.5 pp | +0.0 pp |
| 记忆 · 平均延迟（ms） | 3.22 | 5.18 | 5.61 | +1.96 | +0.43 |

## 改写题逐例排名

| 用例与目标文件 | fts | fts_relaxed | hybrid |
| --- | ---: | ---: | ---: |
| `subword_01` · notes/agent-context.md | — | 1 | 2 |
| `subword_02` · notes/security-ssrf.md | — | 1 | 2 |
| `subword_03` · notes/travel-plan.md | — | 1 | 1 |
| `subword_04` · notes/reading-list.md | — | 1 | 1 |
| `subword_05` · notes/docker-deploy.md | — | — | — |

— 表示目标文件未进入前 5。
