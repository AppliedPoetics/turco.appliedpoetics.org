from form_model.poem import Poem, last_word


def test_poem_preserves_stanzas_and_global_line_numbers():
    poem = Poem.from_text("\nFirst line\nSecond line\n\n\nThird line\n\nFourth line\n")
    assert [(line.number, line.stanza) for line in poem.lines] == [
        (1, 1),
        (2, 1),
        (3, 2),
        (4, 3),
    ]
    assert [[line.number for line in stanza] for stanza in poem.stanzas] == [
        [1, 2],
        [3],
        [4],
    ]


def test_last_word_ignores_punctuation_and_keeps_apostrophes():
    assert last_word("And beauty making beautiful old rhyme,") == "rhyme"
    assert last_word("My mother’s...") == "mother’s"
    assert last_word("123 !!!") is None
