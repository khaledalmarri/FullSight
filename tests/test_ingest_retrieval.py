"""Extraction locators, chunking, and the eval-manifest guarantees."""

import json

import pytest

from full_sight.eval.dataset import check_split_disjoint, load_manifest
from full_sight.ingest.extract import extract_document
from full_sight.retrieval.chunking import chunk_units
from full_sight.types import Passage


def _unit(text: str, pid: str = "d:1", locator: str = "p. 1") -> Passage:
    return Passage(id=pid, text=text, source="doc.pdf", locator=locator)


class TestChunking:
    def test_short_unit_passes_through_unchanged(self):
        u = _unit("A short paragraph.")
        assert chunk_units([u]) == [u]

    def test_long_unit_is_split_and_keeps_its_locator(self):
        long_text = " ".join(f"Sentence number {i} about the budget." for i in range(200))
        chunks = chunk_units([_unit(long_text, locator="slide 7")])
        assert len(chunks) > 1
        assert all(c.locator == "slide 7" for c in chunks)
        assert all(c.id.startswith("d:1#") for c in chunks)

    def test_chunks_overlap_so_a_boundary_fact_stays_retrievable(self):
        sents = [f"Fact {i} is recorded here in the document." for i in range(120)]
        chunks = chunk_units([_unit(" ".join(sents))])
        # Consecutive chunks should share some text.
        first_tail = set(chunks[0].text.split()[-8:])
        assert first_tail & set(chunks[1].text.split())

    def test_arabic_sentence_boundaries_are_respected(self):
        text = " ".join(["هذه جملة عربية طويلة عن الميزانية والمنصة الرقمية؟"] * 60)
        chunks = chunk_units([_unit(text)])
        assert len(chunks) > 1
        assert all(c.text.strip() for c in chunks)


class TestExtraction:
    def test_plain_text_gets_paragraph_locators(self, tmp_path):
        p = tmp_path / "notes.txt"
        p.write_text("First block.\n\nSecond block.\n\nThird block.", encoding="utf-8")
        doc = extract_document(p)
        assert doc.error is None
        assert [u.locator for u in doc.units] == ["¶ 1", "¶ 2", "¶ 3"]

    def test_arabic_indic_digits_normalised(self, tmp_path):
        p = tmp_path / "a.txt"
        p.write_text("الميزانية ١٤ مليون درهم", encoding="utf-8")
        doc = extract_document(p)
        assert "14" in doc.units[0].text

    def test_unsupported_type_is_reported_not_raised(self, tmp_path):
        p = tmp_path / "x.xyz"
        p.write_text("data", encoding="utf-8")
        doc = extract_document(p)
        assert doc.units == []
        assert "unsupported" in doc.error

    def test_missing_file_is_reported_not_raised(self, tmp_path):
        doc = extract_document(tmp_path / "absent.txt")
        assert doc.error and doc.units == []

    def test_docx_roundtrip(self, tmp_path):
        docx = pytest.importorskip("docx")
        p = tmp_path / "brief.docx"
        d = docx.Document()
        d.add_heading("Budget", level=1)
        d.add_paragraph("The allocation is fourteen million dirhams.")
        d.save(str(p))
        doc = extract_document(p)
        assert doc.units
        assert "fourteen million" in " ".join(u.text for u in doc.units)


class TestManifest:
    def _write(self, tmp_path, records):
        p = tmp_path / "manifest.jsonl"
        p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records),
                     encoding="utf-8")
        return p

    def test_loads_and_filters_by_split(self, tmp_path):
        p = self._write(tmp_path, [
            {"id": "a", "meeting": "m1", "audio": "a.wav", "reference": "x",
             "split": "train"},
            {"id": "b", "meeting": "m2", "audio": "b.wav", "reference": "y",
             "split": "test"},
        ])
        assert [u.id for u in load_manifest(p, split="test")] == ["b"]

    def test_missing_required_field_raises_with_line_number(self, tmp_path):
        p = self._write(tmp_path, [{"id": "a", "audio": "a.wav"}])
        with pytest.raises(ValueError, match="reference"):
            load_manifest(p)

    def test_absent_manifest_explains_how_to_make_one(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="make_manifest|EVALUATION"):
            load_manifest(tmp_path / "nope.jsonl")

    def test_speaker_leak_across_splits_is_detected(self, tmp_path):
        p = self._write(tmp_path, [
            {"id": "a", "meeting": "m1", "audio": "a.wav", "reference": "x",
             "speaker": "S1", "split": "train"},
            {"id": "b", "meeting": "m2", "audio": "b.wav", "reference": "y",
             "speaker": "S1", "split": "test"},
        ])
        out = check_split_disjoint(load_manifest(p))
        assert out["disjoint"] is False
        assert out["leaks"]["speakers"]["test|train"] == ["S1"]

    def test_clean_split_reports_disjoint(self, tmp_path):
        p = self._write(tmp_path, [
            {"id": "a", "meeting": "m1", "audio": "a.wav", "reference": "x",
             "speaker": "S1", "split": "train"},
            {"id": "b", "meeting": "m2", "audio": "b.wav", "reference": "y",
             "speaker": "S2", "split": "test"},
        ])
        assert check_split_disjoint(load_manifest(p))["disjoint"] is True
