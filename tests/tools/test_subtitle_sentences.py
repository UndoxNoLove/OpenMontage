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


def _cue_texts(tmp_path, words, **kw):
    import json
    out = tmp_path / "c.json"
    r = SubtitleGen().execute({"segments": [{"words": words}], "format": "json", "break_on_sentence": True,
                               "output_path": str(out), **kw})
    assert r.success, r.error
    return [c["text"] for c in json.loads(out.read_text(encoding="utf-8"))["cues"]]


def test_tokens_split_at_punctuation_are_one_word(tmp_path):
    """Real ASR output: "X -Drive", "Sabe -se" and "1 | ,80m" reached the screen split."""
    ws = [("X", 0, .2), ("-Drive", .2, .5), ("essa.", .5, .8), ("Sabe", 1, 1.2), ("-se", 1.2, 1.3), ("lá.", 1.3, 1.5),
          ("Tipo", 2, 2.2), ("1", 2.2, 2.4), (",80m,", 2.4, 2.9), ("mano.", 2.9, 3.1)]
    words = [{"word": w, "start": a, "end": b} for w, a, b in ws]
    assert _cue_texts(tmp_path, words, max_words_per_cue=2) == ["X-Drive essa.", "Sabe-se lá.", "Tipo 1,80m,", "mano."]


def test_zero_length_word_inside_a_cut_is_kept(tmp_path):
    words = [{"word": "Original,", "start": 5.0, "end": 5.0}, {"word": "senhor.", "start": 5.0, "end": 5.2}]
    assert _cue_texts(tmp_path, words, cuts=[{"in_seconds": 4.0, "out_seconds": 6.0}]) == ["Original, senhor."]


def test_one_word_at_a_time_never_flashes():
    g = SubtitleGen()
    words = _w(("Eu", 0.0, 0.2), ("a", 0.2, 0.24), ("vi", 0.24, 0.5), ("hoje.", 0.6, 0.9), ("Ali", 2.0, 2.0))
    cues = g._build_cues([{"words": words}], 1, 42, {"sentence": True, "min_cue": 0.15})
    g._hold_cues(cues, 0.15)
    assert _texts(cues) == ["Eu", "a vi", "hoje.", "Ali"]
    assert all(c["end"] - c["start"] >= 0.15 - 1e-9 for c in cues)
    assert cues[1]["end"] == cues[2]["start"]            # short gap: no blink
    assert cues[2]["end"] < cues[3]["start"]             # real pause: the screen clears
    assert cues[1]["words"][-1]["end"] == cues[1]["end"]  # the highlight holds with the cue


def test_one_word_without_min_cue_is_plain():
    cues = SubtitleGen()._build_cues([{"words": WORDS[:5]}], 1, 42, {"sentence": True})
    assert _texts(cues) == ["esse", "carro", "Como", "vocês", "sabem,"]
