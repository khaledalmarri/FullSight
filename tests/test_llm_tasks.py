"""LLM task plumbing, with the model replaced by a scripted stub.

What is tested is the contract around the model — citation resolution, the
decline path, translation caching and context shape — not the model's output
quality, which is what the human evaluation is for.
"""

import json

import pytest

import full_sight.llm.tasks as tasks
from full_sight.types import Passage, TranscriptSegment


class StubLLM:
    """Returns queued replies and records the messages it was given."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []

    def chat(self, messages, max_tokens=None, temperature=None):
        self.seen.append(messages)
        return self.replies.pop(0) if self.replies else ""


@pytest.fixture
def stub(monkeypatch):
    holder = {}

    def install(replies):
        llm = StubLLM(replies)
        holder["llm"] = llm
        monkeypatch.setattr(tasks, "load_llm", lambda: llm)
        return llm

    return install


class FakeStore:
    """A store whose search results and id lookups are fixed."""

    def __init__(self, passages, hits=None):
        self._by_id = {p.id: p for p in passages}
        self._hits = hits if hits is not None else passages

    @property
    def passages(self):
        return list(self._by_id.values())

    def get(self, pid):
        return self._by_id.get(pid)

    def search(self, query, top_k=None, min_score=None, kinds=None):
        from full_sight.types import RetrievedPassage

        return [RetrievedPassage(passage=p, score=0.8) for p in self._hits]


def _passage(pid="brief:1", text="The allocation is fourteen million dirhams."):
    return Passage(id=pid, text=text, source="brief.docx", locator="§ 2")


# --------------------------------------------------------------------------- #
# Question answering
# --------------------------------------------------------------------------- #

class TestAnswerQuestion:
    def test_cited_answer_resolves_ids_to_human_citations(self, stub):
        stub([json.dumps({"available": True, "answer": "Fourteen million dirhams.",
                          "citations": ["brief:1"]})])
        a = tasks.answer_question("What is the allocation?", FakeStore([_passage()]))
        assert a.available is True
        assert a.citations == ["brief.docx (§ 2)"]

    def test_invented_citation_is_dropped(self, stub):
        # A citation the reader cannot open is worse than none.
        stub([json.dumps({"available": True, "answer": "Something.",
                          "citations": ["brief:1", "does_not_exist:9"]})])
        a = tasks.answer_question("q", FakeStore([_passage()]))
        assert a.citations == ["brief.docx (§ 2)"]

    def test_available_answer_with_no_usable_citation_is_downgraded(self, stub):
        stub([json.dumps({"available": True, "answer": "Claimed without support.",
                          "citations": ["invented:1"]})])
        a = tasks.answer_question("q", FakeStore([_passage()]))
        assert a.available is False

    def test_declined_answer_is_never_blank(self, stub):
        # The model commonly returns available=false with an empty answer.
        stub([json.dumps({"available": False, "answer": "", "citations": []})])
        a = tasks.answer_question("How many engineers?", FakeStore([_passage()]))
        assert a.available is False
        assert a.text == tasks._UNAVAILABLE["en"]

    def test_declined_answer_carries_no_citations(self, stub):
        # Citations assert support for an answer; a decline has none to support.
        # The retrieved passages stay on `supporting` as evidence.
        stub([json.dumps({"available": False, "answer": "Not stated.",
                          "citations": ["brief:1"]})])
        a = tasks.answer_question("q", FakeStore([_passage()]))
        assert a.citations == []
        assert len(a.supporting) == 1

    def test_declined_answer_in_arabic_when_asked_in_arabic(self, stub):
        stub([json.dumps({"available": False, "answer": ""})])
        a = tasks.answer_question("كم عدد المهندسين؟", FakeStore([_passage()]))
        assert a.language == "ar"
        assert a.text == tasks._UNAVAILABLE["ar"]

    def test_no_retrieval_hits_declines_without_calling_the_model(self, stub):
        llm = stub([])
        a = tasks.answer_question("q", FakeStore([_passage()], hits=[]))
        assert a.available is False
        assert a.text == tasks._UNAVAILABLE["en"]
        assert llm.seen == []          # nothing to ground an answer in

    def test_unparseable_reply_declines_but_keeps_the_evidence(self, stub):
        stub(["I cannot produce JSON today."])
        a = tasks.answer_question("q", FakeStore([_passage()]))
        assert a.available is False
        assert a.text
        assert len(a.supporting) == 1

    def test_empty_question_short_circuits(self, stub):
        llm = stub([])
        a = tasks.answer_question("   ", FakeStore([_passage()]))
        assert a.available is False and llm.seen == []


# --------------------------------------------------------------------------- #
# Translation
# --------------------------------------------------------------------------- #

class TestTranslation:
    def test_text_already_in_target_is_not_sent_to_the_model(self, stub):
        llm = stub([])
        assert tasks.translate_text("The budget was approved", "en") == "The budget was approved"
        assert llm.seen == []

    def test_arabic_is_normalised_to_msa_without_rewriting_original(self, stub):
        llm = stub(["نريد مراجعة الخطة"])
        segment = TranscriptSegment(id="dialect", start=0, end=1, text="نبا نراجع الخطة")
        assert tasks.translate_segment(segment, "ar") == "نريد مراجعة الخطة"
        assert segment.text == "نبا نراجع الخطة"
        assert len(llm.seen) == 1

    def test_context_is_a_completed_prior_exchange_not_inline_text(self, stub):
        """The shape that stops context leaking into the output.

        Inline context was translated and prepended, so a caption carried the
        previous caption too. As a finished assistant turn there is nothing left
        for the model to translate.
        """
        llm = stub(["اليوم نراجع البرنامج."])
        tasks.translate_text("Today we review the programme.", "ar",
                             example=("Good morning.", "صباح الخير."))
        roles = [m["role"] for m in llm.seen[0]]
        assert roles == ["system", "user", "assistant", "user"]
        assert llm.seen[0][2]["content"] == "صباح الخير."
        # The previous source appears only in its own turn, never in the request.
        assert "Good morning." not in llm.seen[0][-1]["content"]

    def test_no_example_means_no_extra_turns(self, stub):
        llm = stub(["مرحبا"])
        tasks.translate_text("Hello", "ar")
        assert [m["role"] for m in llm.seen[0]] == ["system", "user"]

    def test_segment_translation_is_cached(self, stub):
        llm = stub(["مرحبا"])
        seg = TranscriptSegment(id="s1", start=0, end=1, text="Hello")
        assert tasks.translate_segment(seg, "ar") == "مرحبا"
        assert tasks.translate_segment(seg, "ar") == "مرحبا"
        assert len(llm.seen) == 1          # second call served from the cache

    def test_original_needs_no_model(self, stub):
        llm = stub([])
        seg = TranscriptSegment(id="s1", start=0, end=1, text="Hello")
        assert tasks.translate_segment(seg, "original") == "Hello"
        assert llm.seen == []

    def test_previous_segment_is_used_only_when_already_translated(self, stub):
        llm = stub(["ثانيا"])
        prev = TranscriptSegment(id="s1", start=0, end=1, text="First")
        cur = TranscriptSegment(id="s2", start=1, end=2, text="Second")
        tasks.translate_segment(cur, "ar", previous=prev)
        # prev has no Arabic yet, so no example turn and no extra model call.
        assert [m["role"] for m in llm.seen[0]] == ["system", "user"]

    @pytest.mark.parametrize("raw,clean", [
        ("Translation: مرحبا", "مرحبا"),
        ('"hello there"', "hello there"),
        ("الترجمة: نعم", "نعم"),
        ("  spaced  ", "spaced"),
    ])
    def test_wrapper_stripping(self, raw, clean):
        assert tasks._clean_translation(raw) == clean


# --------------------------------------------------------------------------- #
# Agenda and summary parsing
# --------------------------------------------------------------------------- #

class TestAgenda:
    def test_items_parsed_with_resolved_citations(self, stub):
        stub([json.dumps({"items": [
            {"title_ar": "الميزانية", "title_en": "Budget",
             "detail_ar": "تفاصيل", "detail_en": "detail",
             "citations": ["brief:1"]},
        ]})])
        items = tasks.generate_agenda(FakeStore([_passage()]), n_items=1)
        assert len(items) == 1
        assert items[0].title_en == "Budget"
        assert items[0].citations == ["brief.docx (§ 2)"]

    def test_no_documents_means_no_model_call(self, stub):
        llm = stub([])
        assert tasks.generate_agenda(FakeStore([])) == []
        assert llm.seen == []

    def test_unparseable_reply_yields_no_items(self, stub):
        stub(["sorry, no"])
        assert tasks.generate_agenda(FakeStore([_passage()])) == []

    def test_titleless_items_are_skipped(self, stub):
        stub([json.dumps({"items": [{"detail_en": "orphan detail"}]})])
        assert tasks.generate_agenda(FakeStore([_passage()])) == []

    def test_titles_only_and_repeats_dropped(self, stub):
        stub([json.dumps({"items": [
            {"title_ar": "الميزانية", "title_en": "Budget", "detail_en": "ignored", "citations": []},
            {"title_ar": "الميزانية", "title_en": "budget", "citations": []},
            {"title_ar": "الجدول الزمني", "title_en": "Project timeline", "citations": []},
        ]})])
        items = tasks.generate_agenda(FakeStore([_passage()]))
        assert [i.title_en for i in items] == ["Budget", "Project timeline"]
        assert all(i.detail_en == "" and i.detail_ar == "" for i in items)

    def test_rewrite_sends_instruction_and_current_agenda(self, stub):
        llm = stub([json.dumps({"items": [{"title_ar": "المخاطر", "title_en": "Delivery risks"}]})])
        current = tasks.AgendaItem(id="ag1", title_ar="الميزانية", title_en="Budget")
        items = tasks.rewrite_agenda(FakeStore([_passage()]), [current], "focus on risks")
        assert [i.title_en for i in items] == ["Delivery risks"]
        prompt = str(llm.seen[-1])
        assert "focus on risks" in prompt and "Budget" in prompt


class TestSummary:
    def _segments(self):
        return [TranscriptSegment(id="s1", start=0, end=5, text="We agreed on four million.",
                                  speaker="S1", is_final=True)]

    def test_owner_kept_only_when_named(self, stub):
        stub([json.dumps({
            "topics_en": ["Budget"], "topics_ar": ["الميزانية"],
            "decisions_en": ["Four million"], "decisions_ar": ["أربعة ملايين"],
            "actions": [
                {"description_en": "Prepare doc", "description_ar": "إعداد",
                 "owner": "Fatima", "citations": ["00:03"]},
                {"description_en": "Decide headcount", "description_ar": "تحديد",
                 "owner": "unknown"},
                {"description_en": "Circulate minutes", "description_ar": "تعميم",
                 "owner": None},
            ],
        })])
        s = tasks.summarise_meeting(self._segments())
        assert [a.owner for a in s.actions] == ["Fatima", None, None]
        assert s.topics_en == ["Budget"] and s.topics_ar == ["الميزانية"]
        assert s.approved is False        # never approved by the model

    def test_empty_transcript_needs_no_model(self, stub):
        llm = stub([])
        assert tasks.summarise_meeting([]).topics_en == []
        assert llm.seen == []

    def test_unparseable_reply_yields_an_empty_summary(self, stub):
        stub(["not json"])
        s = tasks.summarise_meeting(self._segments())
        assert s.topics_en == [] and s.actions == []

    def test_malformed_reply_is_retried_once(self, stub):
        llm = stub(["{not json", json.dumps({"topics_en": ["Budget"], "topics_ar": ["الميزانية"]})])
        assert tasks.summarise_meeting(self._segments()).topics_en == ["Budget"]
        assert len(llm.seen) == 2

    def test_english_in_the_arabic_slot_is_moved_and_translated(self, stub):
        # Seen on a real meeting: English text in description_ar, description_en empty.
        llm = stub([
            json.dumps({"actions": [{"description_ar": "Prepare a customer survey",
                                     "description_en": "", "owner": "Sara"}]}),
            "إعداد استبيان للعملاء",
        ])
        a = tasks.summarise_meeting(self._segments()).actions[0]
        assert a.description_en == "Prepare a customer survey"
        assert a.description_ar == "إعداد استبيان للعملاء"
        assert len(llm.seen) == 2  # one summary call, one translation

    def test_missing_side_of_a_decision_is_translated(self, stub):
        stub([json.dumps({"decisions": [{"text_ar": "تخفيض الميزانية", "text_en": ""}]}),
              "Cut the budget"])
        s = tasks.summarise_meeting(self._segments())
        assert s.decisions_en == ["Cut the budget"] and s.decisions_ar == ["تخفيض الميزانية"]

    @pytest.mark.parametrize("due, spoken, expected", [
        ("25/12/2024", "before 25 December", "25/12"),
        ("2024-12-15", "by the fifteenth", "15/12"),
        ("December 28, 2024", "on 28 December", "December 28"),
        ("18 ديسمبر", "قبل 18 ديسمبر", "18 ديسمبر"),
        ("5 January 2027", "launch on 5 January 2027", "5 January 2027"),  # said, so kept
        ("within two weeks", "within two weeks", "within two weeks"),
    ])
    def test_invented_year_is_dropped_from_due(self, due, spoken, expected):
        assert tasks._clean_due(due, spoken) == expected

    def test_descriptionless_actions_are_skipped(self, stub):
        stub([json.dumps({"actions": [{"owner": "Someone"}]})])
        assert tasks.summarise_meeting(self._segments()).actions == []


def test_transcript_rendering_keeps_the_end_when_too_long():
    # Decisions and actions cluster at the close of a meeting.
    segs = [TranscriptSegment(id=f"s{i}", start=i, end=i + 1, text=f"line {i} " + "x" * 200)
            for i in range(200)]
    out = tasks._render_transcript(segs, max_chars=2000)
    assert "line 199" in out
    assert "line 0" in out
    assert "omitted for length" in out
    assert len(out) < 2400


def test_passage_rendering_puts_the_id_first_and_flags_ocr():
    rendered = tasks._render_passages([
        Passage(id="d:1", text="scanned text", source="scan.pdf", locator="p. 3", ocr=True),
    ])
    assert rendered.startswith("[d:1]")
    assert "[OCR]" in rendered


def test_numbered_qa_citations_resolve_only_retrieved_evidence(stub):
    stub(['{"available":true,"answer":"fourteen million","citations":["1"]}'])
    answer = tasks.answer_question("What budget?", FakeStore([_passage()]))
    assert answer.available and answer.citations == ["brief.docx (§ 2)"]


def test_qa_cannot_cite_a_store_passage_not_in_retrieved_context(stub):
    visible = _passage()
    hidden = _passage("not-retrieved")
    stub(['{"available":true,"answer":"unsupported","citations":["not-retrieved"]}'])
    answer = tasks.answer_question("What budget?", FakeStore([visible, hidden], hits=[visible]))
    assert not answer.available and answer.text == tasks._UNAVAILABLE["en"]


@pytest.mark.parametrize("cited", ["<1>", "[1]", "passage 1", "#1"])
def test_decorated_citation_ids_still_resolve(stub, cited):
    # Qwen copies the template's "<passage id>" literally; that once turned a
    # correct, cited answer into "not available".
    stub([json.dumps({"available": True, "answer": "AED 7.9 million", "citations": [cited]})])
    answer = tasks.answer_question("What budget?", FakeStore([_passage()]))
    assert answer.available and answer.citations == ["brief.docx (§ 2)"]


def test_citation_by_source_and_locator_resolves_to_retrieved_passage(stub):
    # Gemma 4 cites "file, locator" from the passage header instead of the label.
    stub([json.dumps({"available": True, "answer": "AED 7.9 million",
                      "citations": ["brief.docx, § 2", "other.pdf, p. 9"]})])
    answer = tasks.answer_question("What budget?", FakeStore([_passage()]))
    assert answer.available and answer.citations == ["brief.docx (§ 2)"]


class TestDetailedSummary:
    def _segments(self):
        return [TranscriptSegment(id="s1", start=0, end=5, text="Mariamilkatby signs off by 20 ديسمبر.",
                                  speaker="S1", is_final=True)]

    def test_overview_topic_details_and_per_language_deadlines(self, stub):
        llm = stub([json.dumps({
            "overview_en": "The committee reviewed the pilot.", "overview_ar": "راجعت اللجنة التجربة.",
            "topics": [{"title_en": "Security", "title_ar": "الأمن",
                        "details_en": "Mariam Al Ketbi signs off by 20 December.",
                        "details_ar": "توقّع مريم الكتبي قبل 20 ديسمبر."}],
            "actions": [{"description_en": "Confirm the sign-off", "description_ar": "تأكيد الاعتماد",
                         "owner": "Mariam Al Ketbi", "due_en": "20 December", "due_ar": "20 ديسمبر",
                         "citations": ["00:00"]}],
        })])
        s = tasks.summarise_meeting(self._segments(), reference="fullsight, Mariam Al Ketbi")
        assert s.overview_en == "The committee reviewed the pilot."
        assert s.topics_en == ["Security"] and s.topic_details_ar == ["توقّع مريم الكتبي قبل 20 ديسمبر."]
        a = s.actions[0]
        assert (a.due_en, a.due_ar) == ("20 December", "20 ديسمبر")
        assert "Mariam Al Ketbi" in str(llm.seen[-1])  # reference spellings reach the prompt

    def test_old_single_due_is_routed_by_script(self, stub):
        stub([json.dumps({"topics_en": ["Budget"], "topics_ar": ["الميزانية"],
                          "actions": [{"description_en": "Sign off", "description_ar": "اعتماد",
                                       "due": "20 ديسمبر"}]})])
        s = tasks.summarise_meeting(self._segments())
        assert s.topic_details_en == [""]  # older reply shape still parses
        a = s.actions[0]
        assert a.due == "20 ديسمبر" and a.due_ar == "20 ديسمبر" and a.due_en is None
