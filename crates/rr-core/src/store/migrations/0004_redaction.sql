-- Secret redaction (#14): where a secret was masked in a source's text and by which rule. The
-- original is kept only when the user opted in to reversible redaction.
CREATE TABLE redaction (
    source_id INTEGER NOT NULL REFERENCES source(id) ON DELETE CASCADE,
    start     INTEGER NOT NULL,
    "end"     INTEGER NOT NULL,
    kind      TEXT    NOT NULL,
    original  TEXT,
    PRIMARY KEY (source_id, start)
) WITHOUT ROWID;
