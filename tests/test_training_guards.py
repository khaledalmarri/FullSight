import numpy as np
import pytest

from full_sight.finetune.data import Example, build_splits


def test_shared_speaker_connects_meetings_in_the_same_split():
    examples = [Example(np.zeros(10), str(i), speaker=speaker, group=group)
                for i, (speaker, group) in enumerate([("s1", "m1"), ("s1", "m2"), ("s2", "m3"), ("s3", "m4")])]
    train, dev = build_splits(examples, eval_fraction=.5)
    assert {e.speaker for e in train}.isdisjoint({e.speaker for e in dev})
    assert {e.group for e in train}.isdisjoint({e.group for e in dev})
    assert train and dev


def test_no_group_metadata_is_refused():
    with pytest.raises(ValueError, match="metadata"):
        build_splits([Example(np.zeros(10), "no metadata")])


def test_one_connected_group_cannot_be_split():
    with pytest.raises(ValueError, match="at least two"):
        build_splits([Example(np.zeros(10), "a", "same", "m1"), Example(np.zeros(10), "b", "same", "m2")])


def test_training_never_truncates_audio_against_complete_reference():
    from full_sight.finetune.train_whisper import _prepare
    with pytest.raises(ValueError, match="exceeds 30 seconds"):
        _prepare([Example(np.zeros(16000 * 31), "complete reference")], None)


def test_join_adjacent_merges_only_abutting_clips_of_one_recording():
    from full_sight.finetune.data import join_adjacent
    sr = 16000
    clips = [Example(np.zeros(sr * 8), "a", group="m", span_ms=(0, 8000)),
             Example(np.zeros(sr * 10), "b", group="m", span_ms=(8000, 18000)),
             Example(np.zeros(sr * 5), "c", group="m", span_ms=(18000, 23000)),   # would pass 20 s
             Example(np.zeros(sr), "d", group="m", span_ms=(24000, 25000)),        # gap before it
             Example(np.zeros(sr), "e", group="n", span_ms=(25000, 26000))]        # other recording
    joined = join_adjacent(clips, max_seconds=20)
    assert [e.text for e in joined] == ["a b", "c", "d", "e"]
    assert joined[0].span_ms == (0, 18000) and len(joined[0].audio) == sr * 18


def test_partial_transcripts_are_dropped():
    from full_sight.finetune.data import drop_partial_transcripts
    sr = 16000
    clips = [Example(np.zeros(sr * 16), "one"), Example(np.zeros(sr * 5), "four words of speech")]
    assert [e.text for e in drop_partial_transcripts(clips, 0.8)] == ["four words of speech"]
