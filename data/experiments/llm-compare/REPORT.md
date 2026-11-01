# LLM comparison (development set)

| Metric | Qwen3-4B-Instruct-2507-4bit | gemma-4-26b-a4b-it-4bit | gemma-4-e4b-it-4bit |
|---|---|---|---|
| QA correct | 94% | 94% | 89% |
| QA Arabic | 67% | 67% | 67% |
| QA declines | 100% | 100% | 100% |
| QA cited | 100% | 100% | 100% |
| Decisions | 100% | 100% | 100% |
| Actions | 94% | 82% | 91% |
| Owners | 71% | 100% | 87% |
| Owner errors | 1.0 | 0.0 | 1.3 |
| Deadlines | 97% | 100% | 90% |
| Bad numbers | 0.7 | 0.0 | 0.0 |
| Trap 7.5 | 0.0 | 0.0 | 0.0 |
| Deferred→decided | 0.0 | 0.0 | 0.0 |
| AR≠EN | 0.0 | 0.0 | 0.0 |
| Failed summaries | 0.0 | 0.0 | 0.0 |
| chrF EN | 64.9 | 74.8 | 76.5 |
| chrF MSA | 61.0 | 72.2 | 68.7 |
| Tr numbers | 100% | 100% | 93% |
| MSA not Arabic | 0.0 | 0.0 | 0.0 |
| Agenda OK | 80% | 100% | 100% |
| s/answer | 1.3 | 1.8 | 1.5 |
| s/summary | 8.2 | 6.0 | 8.7 |
| s/caption | 0.29 | 0.43 | 0.36 |
| Peak GB | 3.5 | 15.5 | 5.2 |
