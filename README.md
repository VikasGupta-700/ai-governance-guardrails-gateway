# 🛡️ AI Governance & Guardrails Gateway

[![CI](https://github.com/VikasGupta-700/ai-governance-guardrails-gateway/actions/workflows/ci.yml/badge.svg)](https://github.com/VikasGupta-700/ai-governance-guardrails-gateway/actions/workflows/ci.yml)
[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-prompt--injection--guardrails--classifier-FFD21E?style=flat-square)](https://huggingface.co/VikasGupta700/prompt-injection-guardrails-classifier)
[![Hugging Face Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-prompt--injection--guardrails--eval-FFD21E?style=flat-square)](https://huggingface.co/datasets/VikasGupta700/prompt-injection-guardrails-eval)

An enterprise-grade, low-latency **AI Governance, Risk & Guardrails Gateway** for LLM, RAG, and Agentic AI platforms. Implements **EU AI Act risk-tiering**, **ISO/IEC 42001 (AIMS) hash-chained audit logging**, **DPDPA/GDPR PII & secret redaction**, and **TF-IDF + Logistic Regression prompt-injection screening** in pure Python/NumPy + FastAPI.

> **Defense in depth:** Designed as a pre-inference policy enforcement layer in front of enterprise LLM gateways (AWS Bedrock, Azure OpenAI, GCP Vertex AI) — not a replacement for downstream model safety or network isolation.

---

## Architecture & Capabilities

![Architecture](docs/architecture.svg)

1. **Prompt Injection & Jailbreak Classifier (`src/guardrails/classifier.py`)** — Sub-millisecond TF-IDF unigram/bigram linear classifier + high-signal signature rules.
2. **DPDPA / GDPR / Secrets Redactor (`src/guardrails/pii_redactor.py`)** — Masks Emails, Phone numbers, Aadhaar, PAN, SSN, Credit Cards, and API keys before prompts leave the trust boundary.
3. **EU AI Act & ISO/IEC 42001 Risk Classifier (`src/guardrails/eu_ai_act.py`)** — Maps interactions to `unacceptable` (Art. 5 blocked), `high` (Annex III human-oversight required), `limited` (Art. 50 transparency), or `minimal` tiers.
4. **Tamper-Evident Audit Trail (`src/guardrails/audit_log.py`)** — SHA-256 hash-chained `ImmutableAuditLog` for regulatory traceability.

---

## Reproducible Evaluation Results

Evaluated via 5-fold cross-validation on a **240-example template-generated adversarial & benign benchmark** (`data/adversarial_eval.jsonl` via `python eval/run_eval.py`):

| Metric | Observed Result |
| :--- | :--- |
| Dataset Size | 240 prompts (120 adversarial, 120 benign) |
| 5-Fold CV Accuracy / F1 | 100.0% / 1.000 (on synthetic benchmark) |
| Mean / P95 Inference Latency | 0.055 ms / 0.149 ms |
| Test Suite (`python -m pytest`) | 5/5 passed |

*Note: Synthetic/template-generated benchmarks represent a controlled baseline; production deployments should augment with domain-specific red-team corpora.*

---

## Quickstart

```bash
pip install -r requirements.txt
python -m pytest tests/ -v
python eval/run_eval.py
uvicorn guardrails.api:app --app-dir src --reload
```

See [DESIGN.md](DESIGN.md) for the threat model, cloud mapping, and Architecture Decision Records (ADRs).
