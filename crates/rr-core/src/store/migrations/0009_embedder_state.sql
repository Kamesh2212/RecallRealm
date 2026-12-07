-- Background re-embedding (#22). `active` is the model whose vectors search uses; `building` is
-- the model being filled after `models.embedder` changed, or NULL. One row; absent until an
-- engine with an embedder opens the store.
CREATE TABLE embedder_state (
    id       INTEGER PRIMARY KEY CHECK (id = 1),
    active   INTEGER REFERENCES model(id),
    building INTEGER REFERENCES model(id)
);
