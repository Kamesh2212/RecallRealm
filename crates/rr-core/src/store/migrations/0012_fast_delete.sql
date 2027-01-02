-- Deleting a span checks every chunk that references it (`span_first`, `span_last`). Without an
-- index that is a scan of the whole `chunk` table per deleted span (#29 part F).
CREATE INDEX chunk_span_first ON chunk(span_first);
CREATE INDEX chunk_span_last ON chunk(span_last);
