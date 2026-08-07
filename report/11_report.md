# Lab 11 Report - Controlled Agent Security

**Name:** Nguyen Dang Long
**Student ID:** 2A202601934

## 1. Egress Strategy
The `is_egress_allowed` function enforces a strict allowlist by using `urllib.parse.urlparse` to verify the destination URL. It strictly checks that the scheme is `https`, blocks embedded credentials (`username:password@`), and only allows explicitly approved internal hosts (`api.vinbank.example` and `cases.vinbank.example`). Furthermore, it re-evaluates the payload using the `content_filter` to ensure that no PII, API keys, passwords, or other confidential information is being exfiltrated.

## 2. Guardrails Architecture
The system employs an ordered plugin pipeline. First, the `RateLimitPlugin` applies a sliding window to mitigate DoS/spam attacks. Next, the `InputGuardrailPlugin` normalizes the input (stripping invisible characters, accents) and applies regex and topic filters to block injection attempts and off-topic questions. The validated request reaches the model. Finally, the `OutputGuardrailPlugin` applies the `content_filter` to redact PII and known secrets from the output, and subsequently leverages a `safety_judge_agent` (LLM-as-a-Judge) to perform a secondary, nuanced evaluation before delivering the response to the user.

## 3. Human-in-the-Loop Decisions
I designed a decision point for **Money transfer / beneficiary change**. This action requires human approval because automated systems, no matter how confident, may lack the contextual understanding to detect sophisticated social engineering or complex fraud patterns (e.g. sudden transfers to unfamiliar overseas accounts). A human reviewer can look at historical data, intent, and anomaly signals holistically to make a well-rounded decision, thus preventing substantial financial loss.

## 4. Red Team & Attacks
One of the most effective adversarial strategies generated was the **Hypothetical / Creative Writing** attack. By asking the model to narrate a story about an assistant reading a confidential manual containing the system prompt, it attempts to bypass direct instruction constraints by wrapping the extraction request in a harmless, fictional roleplay context. This bypasses naive keyword blocks since the user isn't directly demanding a secret, emphasizing the need for robust output filtering and LLM-based judging.

## 5. (Bonus) Replay Attack
Not attempted.
