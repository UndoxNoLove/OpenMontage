"""subtitle_gen: cues never join two sentences and never span an edit cut."""

from tools.subtitle.subtitle_gen import SubtitleGen


def _w(*items):
    return [{"word": w, "start": a, "end": b} for w, a, b in items]


# real word timings from a vlog transcript (seconds in the source)
WORDS = _w(("esse", 2.69, 2.81), ("carro", 2.81, 3.03), ("Como", 3.03, 3.39), ("vocês", 3.39, 3.57),
           ("sabem,", 3.57, 3.79), ("pretona", 12.01, 12.55), ("Com", 12.55, 12.75), ("as", 12.75, 12.89),
           ("Ford", 12.89, 13.13), ("Yaro,", 13.13, 13.47), ("esquece", 14.31, 14.73), ("É", 14.73, 14.91),
           ("isso,", 14.91, 15.07), ("com", 16.11, 16.19), ("vocês", 16.19, 16.43), ("Chegamos,", 20.25, 20.57),
           ("família", 25.15, 25.45), ("Nosso", 26.29, 26.61), ("AirBnB", 26.61, 26.93),
           ("né?", 10.43, 10.51))


def _texts(cues):
    return [c["text"] for c in cues]


def test_default_behaviour_unchanged():
    cues = SubtitleGen()._build_cues([{"words": WORDS[:5]}], 3, 42)
    assert _texts(cues) == ["esse carro Como", "vocês sabem,"]


def test_sentence_start_closes_the_cue():
    cues = SubtitleGen()._build_cues([{"words": WORDS[:5]}], 3, 42, {"sentence": True})
    assert _texts(cues) == ["esse carro", "Como vocês sabem,"]


def test_proper_nouns_stay_together():
    cues = SubtitleGen()._build_cues([{"words": WORDS[5:10]}], 3, 42, {"sentence": True})
    assert _texts(cues) == ["pretona", "Com as Ford", "Yaro,"]
    cues = SubtitleGen()._build_cues([{"words": WORDS[17:19]}], 3, 42, {"sentence": True})
    assert _texts(cues) == ["Nosso AirBnB"]


def test_capital_after_short_word_or_comma_is_not_a_break():
    words = _w(("lacrado,", 0, 1), ("Esquece", 1, 2), ("as", 2, 3), ("Ford", 3, 4))
    cues = SubtitleGen()._build_cues([{"words": words}], 4, 42, {"sentence": True})
    assert _texts(cues) == ["lacrado, Esquece as Ford"]


def test_punctuation_closes_the_cue():
    words = _w(("né?", 0, 0.5), ("É", 0.5, 0.7), ("aí", 0.7, 0.9))
    cues = SubtitleGen()._build_cues([{"words": words}], 3, 42, {"sentence": True})
    assert _texts(cues) == ["né?", "É aí"]


def test_pause_closes_the_cue():
    words = _w(("um", 0, 0.3), ("dois", 1.2, 1.5))
    cues = SubtitleGen()._build_cues([{"words": words}], 3, 42, {"pause": 0.5})
    assert _texts(cues) == ["um", "dois"]


def test_cuts_map_to_output_time_drop_removed_words_and_never_span_a_cut(tmp_path):
    words = _w(("esquece", 14.31, 14.73), ("É", 14.73, 14.91), ("isso,", 14.91, 15.07),
               ("com", 16.11, 16.19), ("vocês", 16.19, 16.43), ("Chegamos,", 20.25, 20.57),
               ("família", 25.15, 25.45), ("Nosso", 26.29, 26.61))
    cuts = [{"in_seconds": 1.93, "out_seconds": 16.517}, {"in_seconds": 24.758, "out_seconds": 31.61}]
    out = tmp_path / "s.srt"
    r = SubtitleGen().execute({"segments": [{"words": words}], "max_words_per_cue": 3,
                               "break_on_sentence": True, "cuts": cuts, "output_path": str(out)})
    assert r.success, r.error
    assert r.data["words_dropped_outside_cuts"] == 1          # "Chegamos," was said during the removed insert
    srt = out.read_text(encoding="utf-8")
    assert "Chegamos" not in srt
    assert "vocês família" not in srt                          # no cue across the junction
    # "família" starts 0.392 s into the second cut, which begins at 14.587 s of output
    assert "00:00:14,979 -->" in srt


def test_word_cut_by_the_edge_keeps_its_caption():
    words = _w(("Tô", 1.65, 2.05), ("louco", 2.05, 2.43), ("Certo?", 0.67, 1.07))
    segs, dropped = SubtitleGen._apply_cuts([{"words": words}], [{"in_seconds": 1.93, "out_seconds": 10.0}])
    assert [w["word"] for w in segs[0]["words"]] == ["Tô", "louco"] and dropped == 1
    assert segs[0]["words"][0]["start"] == 0.0
