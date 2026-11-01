# LLM comparison (development set)

| Metric | Qwen3-4B-Instruct-2507-4bit | gemma-4-e2b-it-4bit | gemma-4-e4b-it-4bit | gemma-4-26b-a4b-it-4bit |
|---|---|---|---|---|
| QA correct | 94% | 83% | 89% | 94% |
| QA Arabic | 67% | 67% | 67% | 67% |
| QA declines | 100% | 100% | 100% | 100% |
| QA cited | 100% | 100% | 100% | 100% |
| Decisions | 100% | 100% | 92% | 100% |
| Actions | 91% | 94% | 64% | 73% |
| Owners | 74% | 86% | 100% | 100% |
| Owner errors | 0.7 | 1.3 | 0.0 | 0.0 |
| Deadlines | 100% | 100% | 100% | 100% |
| Bad numbers | 0.0 | 2.0 | 0.0 | 0.0 |
| Trap 7.5 | 0.0 | 0.0 | 0.0 | 0.0 |
| Deferred→decided | 0.0 | 0.0 | 0.0 | 0.0 |
| AR≠EN | 0.0 | 0.0 | 0.0 | 0.0 |
| Failed summaries | 0.0 | 0.0 | 0.0 | 0.0 |
| chrF EN | 64.9 | 84.7 | 76.5 | 74.8 |
| chrF MSA | 61.0 | 59.2 | 68.7 | 72.2 |
| Tr numbers | 100% | 100% | 93% | 100% |
| MSA not Arabic | 0.0 | 2.0 | 0.0 | 0.0 |
| Agenda OK | 80% | 100% | 100% | 100% |
| s/answer | 1.3 | 0.5 | 1.4 | 1.8 |
| s/summary | 7.9 | 3.8 | 6.9 | 5.3 |
| s/caption | 0.30 | 0.24 | 0.36 | 0.43 |
| Peak GB | 3.5 | 3.5 | 5.2 | 15.5 |
