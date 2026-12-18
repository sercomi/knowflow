from knowflow.application.dto.citation import Citation


class CitationEvaluator:
    def evaluate(
        self,
        citations: tuple[Citation, ...],
        expected_citation_ids: frozenset[str],
    ) -> float:
        actual_ids = {str(citation.chunk_id) for citation in citations}

        if not actual_ids and not expected_citation_ids:
            return 1.0

        if not actual_ids or not expected_citation_ids:
            return 0.0

        true_positives = len(actual_ids & expected_citation_ids)

        precision = true_positives / len(actual_ids)
        recall = true_positives / len(expected_citation_ids)

        if precision + recall == 0.0:
            return 0.0

        return 2 * precision * recall / (precision + recall)
