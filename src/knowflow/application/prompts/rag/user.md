## Question

{query}

## Evidence

{context}

## Allowed evidence IDs

{evidence_ids}

Answer the question using only the provided evidence.

If the evidence is insufficient, ambiguous, or does not answer the question:

- Set "abstained" to true.
- Return an empty "evidence_ids" array.
- Explain briefly why the available evidence is insufficient.

Otherwise:

- Set "abstained" to false.
- Return only evidence IDs from the allowed list that directly support the answer.

Do not use external knowledge, assumptions, or information not present in the evidence.
