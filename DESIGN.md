# Design, Threat Model & Architecture Decision Records (ADRs)

## 1. Enterprise Threat Model
- **Prompt Injection & Indirect RAG Poisoning:** Mitigated via pre-inference TF-IDF + signature classifier (`PromptInjectionClassifier`) before context reaches the LLM.
- **PII / Regulated Data Exfiltration (DPDPA, GDPR):** Mitigated via deterministic regex/entity redaction (`redact_pii`) prior to external LLM API calls.
- **Regulatory Non-Compliance (EU AI Act, ISO/IEC 42001):** Mitigated via `assess_eu_ai_act_risk` policy gates and SHA-256 hash-chained audit records (`ImmutableAuditLog`).

## 2. Cloud Deployment Mapping
- **AWS:** API Gateway -> ECS Fargate / Lambda (Gateway) -> Bedrock Guardrails -> CloudWatch / S3 Object Lock (Audit).
- **Azure:** Azure API Management -> AKS / Container Apps (Gateway) -> Azure OpenAI + Purview -> Immutable Blob Storage.
- **GCP:** Apigee / Cloud Run -> Vertex AI -> Cloud Logging / BigQuery Audit Sink.

## 3. Architecture Decision Records
- **ADR-001 (Zero-GPU Pre-Screening):** Use a sub-millisecond linear TF-IDF classifier in the synchronous critical path (<0.2 ms P95) instead of a heavyweight transformer guard model, reserving LLM-as-a-judge for asynchronous audit sampling.
- **ADR-002 (Fail-Closed Hash Chaining):** Every decision emits a SHA-256 hash-chained record so tampering with historical governance logs is immediately detectable via `verify_chain()`.
