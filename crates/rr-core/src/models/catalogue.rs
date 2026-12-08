//! The model catalogue: every model the engine can run, pinned to a revision and checksummed.
//!
//! These are the ONNX exports the benchmark harness runs through fastembed, file for file, so
//! the engine's vectors match the ones the reference recipe was measured with (issue #17).
//! Adding a model means adding its pinned files here; nothing is fetched that is not listed.

use super::{FileSpec, ModelSpec, Pooling};

const SPECIAL_TOKENS: FileSpec = FileSpec {
    path: "special_tokens_map.json",
    sha256: "5d5b662e421ea9fac075174bb0688ee0d9431699900b90662acd44b2a350503a",
    size: 695,
};
const BGE_TOKENIZER: FileSpec = FileSpec {
    path: "tokenizer.json",
    sha256: "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    size: 711_396,
};
const BGE_TOKENIZER_CONFIG: FileSpec = FileSpec {
    path: "tokenizer_config.json",
    sha256: "0b29c7bfc889e53b36d9dd3e686dd4300f6525110eaa98c76a5dafceb2029f53",
    size: 1_242,
};

const MS_MINILM_REPO: &str = "Xenova/ms-marco-MiniLM-L-6-v2";
const MS_MINILM_REVISION: &str = "a09144355adeed5f58c8ed011d209bf8ee5a1fec";
const MS_MINILM_CONFIG: FileSpec = FileSpec {
    path: "config.json",
    sha256: "d827779a72d27ae68cf878a6fc2e954542663fe21ca515d9f4783fc96be2d37e",
    size: 824,
};
const MS_MINILM_SPECIAL_TOKENS: FileSpec = FileSpec {
    path: "special_tokens_map.json",
    sha256: "b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3",
    size: 125,
};

/// Every catalogued model.
pub const CATALOGUE: &[ModelSpec] = &[
    ModelSpec {
        name: "bge-small",
        kind: "embedder",
        repo: "Qdrant/bge-small-en-v1.5-onnx-Q",
        revision: "aa8f8b060edb00e03bfdd08813a2949946c8ba55",
        files: &[
            FileSpec {
                path: "config.json",
                sha256: "13582bcf2effc85b7bf3d3f5532e686bc1c9ce86bb009d10f0ec33cbe92299dd",
                size: 706,
            },
            FileSpec {
                path: "model_optimized.onnx",
                sha256: "51f1bd0addd6e859e42c2c8021a5e5461385bb676a649f4b269aa445449f2431",
                size: 66_465_124,
            },
            SPECIAL_TOKENS,
            BGE_TOKENIZER,
            BGE_TOKENIZER_CONFIG,
        ],
        onnx: "model_optimized.onnx",
        dim: 384,
        pooling: Pooling::Cls,
        query_prefix: "",
        passage_prefix: "",
    },
    ModelSpec {
        name: "bge-base",
        kind: "embedder",
        repo: "Qdrant/bge-base-en-v1.5-onnx-Q",
        revision: "199291fdd1aa89faf9c20b722dc72ad5e17aa0d0",
        files: &[
            FileSpec {
                path: "config.json",
                sha256: "86f84a5285de7f1ee673f712387219ef1e261ec27dcd870e793a80f9da1aaa3b",
                size: 740,
            },
            FileSpec {
                path: "model_optimized.onnx",
                sha256: "4e556722bc4f65716c544c8a931f1e90fb3f866e5741fd93a96f051d673339c7",
                size: 217_824_172,
            },
            SPECIAL_TOKENS,
            BGE_TOKENIZER,
            BGE_TOKENIZER_CONFIG,
        ],
        onnx: "model_optimized.onnx",
        dim: 768,
        pooling: Pooling::Cls,
        query_prefix: "",
        passage_prefix: "",
    },
    ModelSpec {
        name: "minilm",
        kind: "embedder",
        repo: "Qdrant/all-MiniLM-L6-v2-onnx",
        revision: "d13954661f83248295ba75c1ed411eef3b7b936e",
        files: &[
            FileSpec {
                path: "config.json",
                sha256: "1b4d8e2a3988377ed8b519a31d8d31025a25f1c5f8606998e8014111438efcd7",
                size: 650,
            },
            FileSpec {
                path: "model.onnx",
                sha256: "bbd7b466f6d58e646fdc2bd5fd67b2f5e93c0b687011bd4548c420f7bd46f0c5",
                size: 90_387_630,
            },
            SPECIAL_TOKENS,
            FileSpec {
                path: "tokenizer.json",
                sha256: "851ca67100d372ca3ae031a6abd168f53489eebfd7d89523f35c5c9b4d372c3c",
                size: 711_649,
            },
            FileSpec {
                path: "tokenizer_config.json",
                sha256: "abda01c8c14c5151ae498aceb30db406d6b91242c394fd88d3b6fd5a63a101e6",
                size: 1_412,
            },
        ],
        onnx: "model.onnx",
        dim: 384,
        pooling: Pooling::Mean,
        query_prefix: "",
        passage_prefix: "",
    },
    // Cross-encoder rerankers (`kind: "reranker"`): `dim` is the single relevance logit, and
    // `pooling` is unused. The tokenizer files are byte-identical to the BGE ones.
    ModelSpec {
        name: "ms-minilm",
        kind: "reranker",
        repo: MS_MINILM_REPO,
        revision: MS_MINILM_REVISION,
        files: &[
            MS_MINILM_CONFIG,
            FileSpec {
                path: "onnx/model_quantized.onnx",
                sha256: "e9d8ebf845c413e981c175bfe49a3bfa9b3dcce2a3ba54875ee5df5a58639fbe",
                size: 23_143_499,
            },
            MS_MINILM_SPECIAL_TOKENS,
            BGE_TOKENIZER,
            BGE_TOKENIZER_CONFIG,
        ],
        onnx: "onnx/model_quantized.onnx",
        dim: 1,
        pooling: Pooling::Cls,
        query_prefix: "",
        passage_prefix: "",
    },
    ModelSpec {
        name: "ms-minilm-fp32",
        kind: "reranker",
        repo: MS_MINILM_REPO,
        revision: MS_MINILM_REVISION,
        files: &[
            MS_MINILM_CONFIG,
            FileSpec {
                path: "onnx/model.onnx",
                sha256: "c623d0bcb99f4622beb413eaef00cfbe5db20df9f1dd982da4b4f26022881870",
                size: 90_992_115,
            },
            MS_MINILM_SPECIAL_TOKENS,
            BGE_TOKENIZER,
            BGE_TOKENIZER_CONFIG,
        ],
        onnx: "onnx/model.onnx",
        dim: 1,
        pooling: Pooling::Cls,
        query_prefix: "",
        passage_prefix: "",
    },
];

/// The catalogued embedder called `name`.
pub fn embedder_spec(name: &str) -> Option<&'static ModelSpec> {
    CATALOGUE
        .iter()
        .find(|m| m.kind == "embedder" && m.name == name)
}

/// The catalogued reranker (cross-encoder) called `name`.
pub fn reranker_spec(name: &str) -> Option<&'static ModelSpec> {
    CATALOGUE
        .iter()
        .find(|m| m.kind == "reranker" && m.name == name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reranker_spec_finds_catalogued_and_rejects_unknown() {
        for name in ["ms-minilm", "ms-minilm-fp32"] {
            let spec = reranker_spec(name).expect("catalogued");
            assert_eq!(spec.kind, "reranker");
            assert_eq!(spec.dim, 1);
            assert!(spec.files.iter().any(|f| f.path == spec.onnx));
            assert!(
                spec.files
                    .iter()
                    .all(|f| f.sha256.len() == 64 && f.size > 0)
            );
        }
        assert_eq!(
            reranker_spec("ms-minilm").unwrap().onnx,
            "onnx/model_quantized.onnx"
        );
        assert_eq!(
            reranker_spec("ms-minilm-fp32").unwrap().onnx,
            "onnx/model.onnx"
        );
        assert!(reranker_spec("nope").is_none());
        // Kinds don't cross: an embedder is not a reranker and vice versa.
        assert!(reranker_spec("bge-small").is_none());
        assert!(embedder_spec("ms-minilm").is_none());
    }
}
