-- What the keyword postings file (`keyword.rrk`, #29) was built from: the keyword index's
-- `seq` and a token written into both the file and this row. The file is used only when both
-- agree, so a restored or swapped database never trusts a file that belongs to another state.
CREATE TABLE keyword_postings (
    id    INTEGER PRIMARY KEY CHECK (id = 1),
    seq   INTEGER NOT NULL,
    token INTEGER NOT NULL
);
