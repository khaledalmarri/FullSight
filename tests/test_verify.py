"""Summary verification: numbers and citations checked against the transcript.

The two regression cases are Qwen3-4B's recorded failures (planner §14,
data/experiments/mixat-whisper-small/qwen-deterministic-smoke.json): the
English decision dropped a leading digit while the Arabic kept it.
"""

import json

import pytest

import full_sight.llm.tasks as tasks
from full_sight.llm.verify import numbers_in, resolve_citations, verify_summary
from full_sight.types import ActionItem, MeetingSummary, TranscriptSegment


def seg(start, text, sid=None):
    return TranscriptSegment(id=sid or f"s{start}", start=start, end=start + 4, text=text, is_final=True)


class TestNumbers:
    @pytest.mark.parametrize("text, expected", [
        ("14 million", {14, 14e6}),
        ("fourteen million", {14, 14e6}),
        ("أربعة عشر مليون", {14, 14e6}),
        ("٢٦٫٥", {26.5}),
        ("14,000,000 AED", {14e6}),
        ("أربعة وعشرين", {24}),
        ("twenty four", {24}),
        ("خمسمية", {500}),
    ])
    def test_digits_and_spoken_numbers(self, text, expected):
        assert numbers_in(text) == expected

    def test_ambiguous_words_skipped_only_in_strict_mode(self):
        assert numbers_in("no one objected") == {1}
        assert numbers_in("no one objected", strict=True) == set()


class TestCitations:
    def test_near_miss_snaps_and_invented_is_dropped(self):
        segments = [seg(0, "a"), seg(63, "b")]
        kept, dropped = resolve_citations(["01:05", "09:59", "not a time"], segments)
        assert kept == ["01:03"]
        assert dropped == ["09:59", "not a time"]


@pytest.mark.parametrize("said, wrong_en, ar", [
    ("14", "4", "14"),
    ("26.5", "6.5", "26.5"),
])
def test_recorded_qwen_digit_drops_are_flagged(said, wrong_en, ar):
    segments = [seg(0, f"The committee approved a budget of {said} million dirhams. "
                      "Sara will prepare the report by Friday.")]
    summary = MeetingSummary(
        decisions_en=[f"The committee approved a budget of {wrong_en} million dirhams."],
        decisions_ar=[f"تمت الموافقة على ميزانية بقيمة {ar} مليون درهم."],
        decision_citations=[["00:00"]],
        actions=[ActionItem("ستُعد تقريرًا من قبل سارة بحلول الجمعة.",
                            "Sara will prepare the report by Friday.", "Sara", "Friday", ["00:00"])],
    )
    flags = verify_summary(summary, segments)
    codes = {(f["item"], f["language"], f["code"]) for f in flags}
    assert ("decision", "en", "number_not_in_transcript") in codes
    assert ("decision", "both", "language_mismatch") in codes
    # The correct Arabic and the number-free action raise nothing.
    assert not any(f["language"] == "ar" for f in flags)
    assert not any(f["item"] == "action" for f in flags)


def test_supported_figure_written_differently_is_not_flagged():
    segments = [seg(0, "الميزانية أربعة عشر مليون درهم")]
    summary = MeetingSummary(decisions_en=["Budget of 14,000,000 AED approved."],
                             decisions_ar=["اعتماد ميزانية 14 مليون درهم."],
                             decision_citations=[["00:01"]])
    assert verify_summary(summary, segments) == []
    assert summary.decision_citations == [["00:00"]]


def test_number_said_elsewhere_is_reported_as_wrong_citation():
    segments = [seg(0, "Hosting will cost 300 thousand."), seg(30, "We move on."), seg(60, "Agreed.")]
    summary = MeetingSummary(decisions_en=["Hosting budget 300 thousand"], decisions_ar=[""],
                             decision_citations=[["01:00"]])
    flags = verify_summary(summary, segments)
    assert [f["code"] for f in flags] == ["number_not_at_citation"]


def test_uncited_item_is_checked_against_the_whole_transcript():
    segments = [seg(0, "Deadline is the 15th.")]
    summary = MeetingSummary(actions=[ActionItem("", "Submit by the 16th", due="16")])
    flags = verify_summary(summary, segments)
    assert flags and flags[0]["code"] == "number_not_in_transcript" and flags[0]["values"] == ["16"]


def test_invented_citation_is_flagged_and_removed():
    segments = [seg(0, "We agreed.")]
    summary = MeetingSummary(actions=[ActionItem("", "Circulate minutes", citations=["45:00"])])
    flags = verify_summary(summary, segments)
    assert summary.actions[0].citations == []
    assert flags[0]["code"] == "citation_not_found"


class StubLLM:
    def __init__(self, replies):
        self.replies, self.seen = list(replies), []

    def chat(self, messages, max_tokens=None, temperature=None):
        self.seen.append(messages)
        return self.replies.pop(0) if self.replies else ""


class TestChunkedSummary:
    def test_long_meeting_is_summarised_in_parts_with_global_timestamps(self, monkeypatch):
        segments = [seg(i * 10, f"line {i} " + "x" * 300) for i in range(60)]
        replies = [json.dumps({
            "topics_en": [f"Topic {k}", "Shared topic"], "topics_ar": [f"موضوع {k}", "موضوع مشترك"],
            "decisions": [{"text_en": f"Decision {k}", "text_ar": f"قرار {k}", "citations": ["00:10"]}],
            "actions": [],
        }) for k in range(10)]
        llm = StubLLM(replies)
        monkeypatch.setattr(tasks, "load_llm", lambda: llm)
        summary = tasks.summarise_meeting(segments, chunk_chars=5_000)

        assert len(llm.seen) > 1
        transcripts = [m[1]["content"] for m in llm.seen]
        # Nothing is dropped: the first, middle and last lines each reach the model.
        for marker in ("line 0 ", "line 30 ", "line 59 "):
            assert sum(marker in t for t in transcripts) == 1
        assert "Part 1 of" in transcripts[0]
        assert summary.topics_en.count("Shared topic") == 1
        assert len(summary.decisions_en) == len(llm.seen) == len(summary.decision_citations)

    def test_short_meeting_is_one_call_without_part_marker(self, monkeypatch):
        llm = StubLLM([json.dumps({"decisions_en": ["Approve"], "decisions_ar": ["اعتماد"]})])
        monkeypatch.setattr(tasks, "load_llm", lambda: llm)
        summary = tasks.summarise_meeting([seg(0, "We approve the plan.")])
        assert len(llm.seen) == 1 and "Part 1" not in llm.seen[0][1]["content"]
        # The older parallel-list form still parses.
        assert summary.decisions_en == ["Approve"] and summary.decision_citations == [[]]

    def test_flags_are_attached_to_the_draft(self, monkeypatch):
        llm = StubLLM([json.dumps({"decisions": [
            {"text_en": "Budget 4 million", "text_ar": "ميزانية 14 مليون", "citations": ["00:00"]}]})])
        monkeypatch.setattr(tasks, "load_llm", lambda: llm)
        summary = tasks.summarise_meeting([seg(0, "Budget is 14 million.")])
        assert any(f["code"] == "number_not_in_transcript" for f in summary.flags)


def test_edit_recomputes_flags_and_persists(api_client):
    from full_sight.session import meeting

    sid = api_client.post("/api/sessions", json={"title": "Flags"}).json()["id"]
    session = meeting.manager.get(sid)
    session.segments = [seg(0, "The budget is 14 million.")]
    session.summary = MeetingSummary()
    res = api_client.patch(f"/api/sessions/{sid}/summary", json={
        "decisions_en": ["Budget 4 million"], "decisions_ar": ["ميزانية 14 مليون"],
        "decision_citations": [["00:00"]],
    })
    assert res.status_code == 200, res.text
    flags = res.json()["summary"]["flags"]
    assert any(f["code"] == "number_not_in_transcript" for f in flags)

    from full_sight.session import persistence
    restored = persistence._summary_from_dict(session.summary_dict())
    assert restored.flags == session.summary.flags
    assert restored.decision_citations == [["00:00"]]


def test_inline_timestamps_are_not_claimed_numbers():
    segments = [seg(100, "We recommend option B with 4,500 patients.")]
    summary = MeetingSummary(decisions_en=["Recommend Option B, about 4,500 patients [01:40]."],
                             decisions_ar=["التوصية بالخيار ب، نحو 4,500 مريض (01:40)."],
                             decision_citations=[["01:40"]])
    assert verify_summary(summary, segments) == []


def test_spoken_ordinal_supports_a_written_number():
    segments = [seg(0, "قرار المرحلة الثانية من المشروع.")]
    summary = MeetingSummary(decisions_en=["Phase 2 decision"], decisions_ar=["قرار المرحلة 2"],
                             decision_citations=[["00:00"]])
    assert verify_summary(summary, segments) == []
