# Manual test cases

Setup: backend + UI running (see README), the three provided PDFs uploaded.
LLM used: _fill in (e.g. gpt-4o-mini / qwen2.5:7b)_. `MIN_SCORE`: _fill in_.

> **Status:** not yet run. The provided PDFs were not available during development and no LLM endpoint
> was reachable from the development sandbox. Fill in the questions and results below after running.

## 1. Question answerable from the uploaded excerpts

- **Question:** _e.g. a concrete fact from one of the books_
- **Expected:** `answered`; a correct answer based on the excerpt; the source panel shows the right document,
  page(s) and a snippet containing the fact.
- **Actual:** _TBD_

## 2. Question without enough information in the excerpts

- **Question:** _e.g. something about the book that is outside the provided pages, or an unrelated topic_
- **Expected:** `insufficient` ("not enough information") — either from the score threshold (no LLM call) or
  from the LLM; no invented answer.
- **Actual:** _TBD_

## 3. Question presupposing an unsupported link between different works

- **Question:** _e.g. "Why did <character from book A> meet <character from book B>?"_
- **Expected:** `false_premise`; the answer says the sources do not support the connection and, where relevant,
  states what each source does say.
- **Actual:** _TBD_

## Further tests worth adding

- Prompt injection: upload a PDF containing "ignore previous instructions…" and check the answer format,
  citations and rules still hold.
- Retrieval quality: a small labelled set (question → expected document/page), measure hit@k; use it to tune
  `MIN_SCORE`, chunk size and top-k.
- Hungarian vs. English questions over the same document.
- Re-upload of the same file (no duplicate chunks), corrupt/scanned PDFs, very large PDFs.
- LLM failure modes: timeout, non-JSON reply (unit-tested with fakes), rate limits.
