from form_model.pronunciation import CMUDictionary, classify_cmu_rhyme, rime

ENTRIES = {
    "time": [["T", "AY1", "M"]],
    "rhyme": [["R", "AY1", "M"]],
    "tide": [["T", "AY1", "D"]],
    "cat": [["K", "AE1", "T"]],
    "cut": [["K", "AH1", "T"]],
    "summer's": [["S", "AH1", "M", "ER0"]],
}


def test_cmu_lookup_normalizes_curly_apostrophes():
    dictionary = CMUDictionary(ENTRIES)
    assert dictionary.lookup(" SUMMER’S ") == [("S", "AH1", "M", "ER0")]
    assert dictionary.lookup("missing") == []


def test_rime_uses_primary_stress_and_removes_stress_markers():
    assert rime(["R", "IH0", "M", "EH1", "D", "IY0"]) == ("EH", "D", "IY")
    assert rime(["T", "AY2", "M"]) == ("AY", "M")
    assert rime(["P", "L", "T"]) == ()


def test_cmu_rhyme_relations():
    assert classify_cmu_rhyme(ENTRIES["time"], ENTRIES["rhyme"]) == "perfect"
    assert classify_cmu_rhyme(ENTRIES["time"], ENTRIES["tide"]) == "assonance"
    assert classify_cmu_rhyme(ENTRIES["cat"], ENTRIES["cut"]) == "slant"
    assert classify_cmu_rhyme(ENTRIES["time"], ENTRIES["cat"]) is None
