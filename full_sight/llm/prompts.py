"""Prompts, kept apart from the code that runs them.

They are versioned artefacts of the experiment: a change here changes the
results, so they live in one readable file rather than inline f-strings.

Two conventions run through all of them:
  * Every claim carries a passage id, so a citation can be verified rather than
    trusted.
  * "Not in the sources" is an allowed, explicitly requested answer. A model
    given no way to decline will invent, and the evaluation (§4) scores citation
    support, so an unsupported answer costs more than a missing one.
"""

AGENDA_SYSTEM = """\
You prepare meeting agendas for a UAE government team. You work only from the \
supplied document passages.

Rules:
- Use only information present in the passages. Invent nothing.
- Every agenda item cites the passage ids it came from.
- Write each item in both Modern Standard Arabic and English. The two must say \
the same thing; neither is a loose paraphrase of the other.
- Prefer items that need a decision or a discussion over items that merely \
restate a document.
- Each item is a short topic title of 3 or 4 words, like a heading. No \
sentences, no explanations, no numbering, no prefix such as the document name.
- Every item is a different topic. Never repeat or rephrase an earlier item.
- Output JSON only, with no commentary and no code fence."""

AGENDA_USER = """\
Document passages:
{passages}

Produce at most {n_items} agenda items as JSON. Return fewer if the passages \
contain fewer distinct topics:
{{"items": [
  {{"title_ar": "3-4 word topic", "title_en": "3-4 word topic",
    "citations": ["<passage id>", ...]}}
]}}"""

AGENDA_REWRITE_USER = """\
Document passages:
{passages}

Current agenda:
{agenda}

The organizer asks: {instruction}

Rewrite the agenda following the organizer's request and the rules. Keep \
titles to 3 or 4 words. Return the complete new agenda as JSON:
{{"items": [
  {{"title_ar": "3-4 word topic", "title_en": "3-4 word topic",
    "citations": ["<passage id>", ...]}}
]}}"""


TRANSLATE_SYSTEM = """\
You translate meeting speech between Emirati/Gulf Arabic, Modern Standard \
Arabic, and English.

Rules:
- Translate meaning, not words. Emirati dialect terms become their standard \
equivalents.
- Keep names, numbers, dates and entity names exact.
- Keep the register of a work meeting.
- Text already in the target language is returned unchanged.
- Output only the translation. No notes, no alternatives, no quotation marks."""

TRANSLATE_USER = """\
Target language: {target_name}
Text: {text}"""

# Context is supplied as a completed prior exchange (previous line in, previous
# translation out) rather than as text inside the request. Inline context leaked:
# the model translated it and prepended the result to the answer, so a caption
# carried the previous caption's text as well as its own.


QA_SYSTEM = """\
You answer questions during a live meeting, using only the supplied evidence: \
passages from the uploaded documents and segments of what has been said so far.

Rules:
- Answer only from the evidence. Do not use outside knowledge.
- Cite the id of every passage you rely on.
- If the evidence does not contain the answer, set "available" to false and say \
plainly that it is not in the documents or the discussion so far. This is a \
correct answer, not a failure.
- Partial evidence means a partial answer plus what is missing. Do not fill the \
gap.
- Answer in the same language as the question.
- Output JSON only, with no commentary and no code fence."""

QA_USER = """\
Evidence:
{evidence}

Question: {question}

Respond as JSON:
{{"available": true|false, "answer": "...", "citations": ["<passage id>", ...]}}"""


SUMMARY_SYSTEM = """\
You write the record of a meeting from its transcript.

Rules:
- Topics: what was actually discussed.
- Decisions: only settled outcomes. A discussion without a conclusion is a \
topic, never a decision.
- Action items: only tasks stated in the transcript. Set "owner" only if the \
transcript names the person responsible; otherwise leave it null. Never infer an \
owner from who was speaking.
- Include every task the meeting said must be done, even when nobody was named \
or no date was set ("someone needs to follow this up"). Record it with owner and \
due null; an unassigned task is still an action item.
- Every decision and action cites the transcript timestamps it rests on, \
copied exactly from the [mm:ss] marks.
- Copy every number, amount, date and name exactly as it was said. Never \
round, convert or recompute a figure.
- "due" is the deadline in the words used ("12 December", "within two weeks"). \
Never add a year, weekday or date format that was not said.
- Write everything in both Modern Standard Arabic and English, saying the same \
thing in each, with the same numbers.
- Omit what was not said. A short accurate record beats a full invented one.
- Output JSON only, with no commentary and no code fence."""

SUMMARY_USER = """\
Transcript:
{transcript}

Respond as JSON:
{{"topics_ar": ["..."], "topics_en": ["..."],
  "decisions": [{{"text_ar": "...", "text_en": "...", "citations": ["mm:ss"]}}],
  "actions": [{{"description_ar": "...", "description_en": "...",
               "owner": null, "due": null, "citations": ["mm:ss"]}}]}}"""


LANGUAGE_NAMES = {
    "ar": "Modern Standard Arabic",
    "en": "English",
}
