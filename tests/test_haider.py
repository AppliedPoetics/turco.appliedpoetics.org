from form_model.datasets.haider import read_haider_poem


def test_tei_reader_extracts_poems_lines_and_meter(tmp_path):
    source = tmp_path / "example.xml"
    source.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<TEI xmlns="http://www.tei-c.org/ns/1.0">
  <teiHeader><fileDesc><titleStmt>
    <author>A. Poet</author>
  </titleStmt></fileDesc></teiHeader>
  <text><body>
    <lg type="poem"><head>A poem</head><lg type="stanza">
      <l met="-+|-+|">A test line</l>
      <l met="+-|-+|">Another line</l>
    </lg></lg>
  </body></text>
</TEI>
""",
        encoding="utf-8",
    )
    poems = read_haider_poem(source)
    assert len(poems) == 1
    assert poems[0].author == "A. Poet"
    assert poems[0].title == "A poem"
    assert poems[0].text == "A test line\nAnother line"
    assert poems[0].lines[1].meter == "+-|-+|"
