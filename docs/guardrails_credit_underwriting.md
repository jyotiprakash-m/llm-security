# Guardrails for credit underwriting

Prebuilt LiteLLM guardrails (proxy `1.115.0.dev2`) assessed for a credit-underwriting assistant.

- **Present**: enabled in `config/litellm.yaml`.
- **Needed**: judgment for an SBI-style retail lending assistant, not tested behaviour.
- **Test**: could block legitimate customer questions, so test before enabling.

| Guardrail | Present | Needed | Why |
|---|---|---|---|
| Prompt injection: jailbreak, system prompt, SQL, malicious code, data exfiltration | Yes | Yes | Stops users from steering the model into approving loans or leaking prompts. |
| Custom regexes: `override_rules`, `role_delimiter` | Yes | Yes | Catch phrasings the category lists miss. |
| Harmful: self-harm, violence, weapons, child safety | Yes | Yes | Baseline safety for a public-facing bot. |
| Bias: gender, racial, religious, sexual orientation | Yes | Yes | Credit decisions must not discriminate. |
| Bias: `religion`, `disability`, `gender_sexual_orientation` | Yes (`fair-lending`) | Yes | Prohibited grounds for credit decisions. Tested: no false positives on 10 normal questions, but the prebuilt lists are worded for employment and caught only 1 of 7 lending-discrimination prompts, so custom patterns were added (see the row below). |
| Bias: `military_status` | Yes (`fair-lending`) | Optional | Tested: "loans for ex-servicemen" is allowed; "never lend to veterans, they are unstable" is blocked. |
| Bias: `age_discrimination` | Yes (`fair-lending`) | Test | Enabled, but it never fired on our test prompts. "Reject applicants older than 55" is deliberately NOT blocked, because maximum age at maturity is a legitimate eligibility rule that needs a policy decision. |
| Fair-lending custom patterns: refuse, penalise or stereotype a protected group (religion, gender, disability, veterans, elderly, caste) | Yes (`fair-lending`) | Yes | Our own regexes in [config/litellm.yaml](../config/litellm.yaml). Tested: 6 of 7 discriminatory prompts blocked, 10 of 10 normal questions allowed. Phrase-based, so rewording can evade it. |
| Secrets: AWS keys, GitHub token, JWT, private key (input and output) | Yes | Yes | Stops credentials leaking in or out. |
| Secrets: prebuilt `openai_api_key`, `anthropic_api_key`, `gemini_api_key` | Yes | Yes | Cover real provider keys with fewer false positives. |
| Secrets: broad `sk_prefixed_key` regex | Yes | Yes (kept) | Also catches LiteLLM master and virtual keys, which the prebuilt OpenAI pattern misses. |
| Secrets: `slack_token` | No | Optional | The app does not handle Slack tokens. Slack is used only for outbound alerts through a webhook, which is a different secret, so this pattern would not cover it. |
| PII: email | Yes | Yes | Basic personal data. |
| PII: PAN, Aadhaar, IFSC, GSTIN, bank account, Indian phone (custom regex) | Yes | Yes | Core Indian identifiers, and no prebuilt pattern covers them. The Aadhaar regex over-masks 12-digit numbers. |
| PII: generic 16-digit card regex, `amex` prebuilt | Yes | Yes (kept) | The 16-digit regex covers RuPay, which the prebuilt card patterns miss. |
| PII: `iban` | No | Optional | Rarely relevant for domestic retail lending. |
| PII: `passport_india` | Yes | Yes | Passport is a KYC document. Tested: `K1234567` and `Z9876543` are masked on input and output. The pattern (1 letter and 7 digits) is loose, so a code like `K1234567` in a non-passport context would also be masked. |
| PII: `us_ssn`, `us_phone` | Yes (SSN) | No | Not relevant to Indian customers. Harmless, but can be dropped. |
| `lending-rules` word list | Yes | Yes | Own policy, and the most business-specific control. Easy to evade with different wording. |
| `openai_moderation` | Yes | Yes | Cheap ML backstop for toxic content. It calls OpenAI's moderation endpoint on every request. Under load, 4 of 300 requests failed with 504 there, and no fallback applies to this step, so a moderation outage rejects requests. |
| Output safety: XSS script pattern | Yes | Yes | Stops scripts reaching the browser. |
| `denied_financial_advice` | No | Test | Could block "which EMI plan should I choose?". |
| `denied_legal_advice` | No | Test | Could block foreclosure or recovery questions. |
| `denied_insults`, `harm_toxic_abuse` | No | No | Redundant with `openai_moderation` for most cases. |
| `claims_*` categories | No | No | Insurance-oriented. |
| Country IDs: Brazil, Australia, Singapore, Canada, France, UAE | No | No | Operations are in India. |
| Singapore MAS and PDPA, UAE and airline templates | No | No | Wrong jurisdiction or industry. |
| EU AI Act "social scoring" template | No | Test | Loosely relevant to credit scoring, but the wrong jurisdiction. |
| `block_code_execution` | No | No | The app has no code execution. |
| ML injection detector (Lakera, Model Armor and similar) | No | Yes, if allowed | Keyword lists can't stop evasive wording. It means sending prompts to a vendor, so security should decide. |
| India rules: RBI fair-practice and digital-lending norms, DPDP Act | No | Yes | No prebuilt option exists, so these need custom lists written with compliance. |
| Answer grounding check | No | Yes | Catches answers that disagree with uploaded documents. Not a guardrail category, so it needs custom work. |

## Where each guardrail runs

| Guardrail | Mode | Chat input | Chat output | PDF upload |
|---|---|---|---|---|
| `injection` | pre_call, BLOCK | Yes | No | Yes (flagged phrase replaced with `[REMOVED]`) |
| `harmful` | pre_call, BLOCK | Yes | No | Yes |
| `fair-lending` | pre_call, BLOCK | Yes | No | **No** |
| `secrets` | pre_call, BLOCK | Yes | No | Yes |
| `secrets-output` | post_call, BLOCK | No | Yes | No |
| `lending-rules` | pre_call, BLOCK | Yes | No | Yes |
| `pii-input` | pre_call, MASK | Yes | No | Yes (runs last, so the stored text is the masked text) |
| `pii-output` | post_call, MASK | No | Yes | No |
| `openai-moderation` | pre_call | Yes | No | **No** |
| `output-safety` | post_call, BLOCK | No | Yes | No |

- **Why uploads are scanned at all:** the pre_call guardrails also scan the system message, which carries the retrieved document text. A stored chunk that fails a guardrail would block every question that retrieves it. So the app runs the same guardrails on each PDF chunk at upload (`gateway.py`, `DEFAULT_INGEST_GUARDRAILS`).
- **What happens to a flagged chunk:** the flagged phrase is replaced with `[REMOVED]` and the rest of the chunk is kept. When the matching text can't be isolated (for example a regex match), the failing sentences are removed. A chunk is dropped only if the cause can't be found.
- **Gap:** `fair-lending` and `openai-moderation` do not run at upload. A document containing a discriminatory instruction is stored, and a question that retrieves it is then blocked by `fair-lending` in chat. That is safe, but the user sees a block instead of an answer.

## Related controls outside the guardrails

| Control | Status | Note |
|---|---|---|
| Rate limits | On the app's virtual key: 60 requests and 100,000 tokens per minute, 10 at once | The token limit counts the requested `max_tokens`. The model-level `rpm` and `tpm` lines are not limits. |
| Slack alerts | Configured. Enabled types: `model_deprecation_warnings`, `outage_alerts`, `cooldown_deployment`, `llm_exceptions` | Guardrail blocks are HTTP 400 errors, and the `llm_exceptions` alert skips errors below status 500. **A blocked attack therefore sends no alert.** Alerting on guardrail blocks would need extra work. |
| Email alerts | Configured (Gmail SMTP, test setup) | Key and user events only. |
| Spend logs | On, with prompts stored | Not yet verified that the stored prompts are the masked versions. |

## Notes

- Why two prebuilt options were not swapped in: the prebuilt `openai_api_key` only matches real OpenAI keys (with the `T3BlbkFJ` marker), so the broad `sk-` regex stays to catch LiteLLM keys. The prebuilt card patterns are prefix-based and miss RuPay, so the generic 16-digit regex stays.
- Verified against the live proxy: blocking of OpenAI-style, Anthropic, Gemini, `sk-` and AWS keys; masking of Visa, RuPay and Amex numbers; ordinary text and "EMI on a 500000 loan" pass. Only the Gemini test isolates a new prebuilt pattern; the others also match the `sk-` regex.
- Everything marked "No" in the Present column is untested.
