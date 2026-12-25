//! BPE with `model.continuing_subword_prefix` loaded through `from_json_bytes`.
//!
//! HuggingFace BPE prefixes every symbol after the first before it consults the
//! vocabulary. `abc` with a `##` prefix therefore starts as `a`, `##b`, `##c`,
//! while its merge surfaces stay `ab` and `abc`.

use splintr::{from_json_bytes, Backend};

const PREFIX_JSON: &str = r###"{
  "pre_tokenizer": {"type": "WhitespaceSplit"},
  "model": {
    "type": "BPE",
    "continuing_subword_prefix": "##",
    "vocab": {
      "a": 0, "##b": 1, "##c": 2, "ab": 3, "abc": 4,
      "b": 5, "bc": 6, "a##b##c": 7
    },
    "merges": ["a ##b", "ab ##c", "b ##c"]
  }
}"###;

const PREFIX_AND_SUFFIX_JSON: &str = r###"{
  "model": {
    "type": "BPE",
    "continuing_subword_prefix": "##",
    "end_of_word_suffix": "</w>",
    "vocab": {"a": 0, "##b</w>": 1, "ab</w>": 2, "a##b</w>": 3},
    "merges": ["a ##b</w>"]
  }
}"###;

fn prefix_tokenizer() -> splintr::AnyTokenizer {
    from_json_bytes(PREFIX_JSON.as_bytes()).expect("prefixed BPE json loads")
}

#[test]
fn loads_as_bpe() {
    assert!(matches!(prefix_tokenizer().backend(), Backend::Bpe(_)));
}

#[test]
fn prefixes_continuation_symbols_before_merging() {
    let tokenizer = prefix_tokenizer();

    assert_eq!(tokenizer.encode_raw("a"), vec![0]);
    assert_eq!(tokenizer.encode_raw("ab"), vec![3]);
    assert_eq!(tokenizer.encode_raw("abc"), vec![4]);
    assert_eq!(tokenizer.encode_raw("bc"), vec![6]);
}

#[test]
fn does_not_leak_prefix_markers_into_merge_surfaces() {
    let tokenizer = prefix_tokenizer();

    // `a##b##c` is a vocabulary entry but never a BPE result. The prefixed seed
    // stream merges through raw `ab` and `abc` surfaces instead.
    assert_eq!(tokenizer.encode_raw("abc"), vec![4]);
    assert!(!tokenizer.encode_raw("abc").contains(&7));
}

#[test]
fn continuation_prefix_and_word_suffix_share_the_last_symbol() {
    let tokenizer = from_json_bytes(PREFIX_AND_SUFFIX_JSON.as_bytes())
        .expect("prefixed and suffixed BPE json loads");

    // The last seed is `##b</w>`, while the merged result is `ab</w>`.
    assert_eq!(tokenizer.encode_raw("ab"), vec![2]);
}

#[test]
fn unmerged_final_continuation_symbol_includes_word_suffix() {
    let json = r###"{
      "model": {
        "type": "BPE",
        "continuing_subword_prefix": "##",
        "end_of_word_suffix": "</w>",
        "vocab": {"a": 0, "##b": 1, "##b</w>": 2},
        "merges": []
      }
    }"###;
    let tokenizer = from_json_bytes(json.as_bytes()).expect("prefixed and suffixed BPE json loads");

    // With no merges, the final continuation seed must resolve `##b</w>`, not `##b`.
    assert_eq!(tokenizer.encode_raw("ab"), vec![0, 2]);
}

#[test]
fn missing_continuation_token_does_not_fall_back_to_the_bare_symbol() {
    let json = r###"{
      "model": {
        "type": "BPE",
        "continuing_subword_prefix": "##",
        "vocab": {"a": 0, "b": 1},
        "merges": []
      }
    }"###;
    let tokenizer = from_json_bytes(json.as_bytes()).expect("prefixed BPE json loads");

    // HuggingFace asks the vocabulary for `##b`, not `b`, at this position.
    assert_eq!(tokenizer.encode_raw("ab"), vec![0]);
}

#[test]
fn ignore_merges_keeps_its_whole_word_lookup() {
    let json = r###"{
      "model": {
        "type": "BPE",
        "continuing_subword_prefix": "##",
        "ignore_merges": true,
        "vocab": {"a": 0, "##b": 1, "ab": 2},
        "merges": []
      }
    }"###;
    let tokenizer = from_json_bytes(json.as_bytes()).expect("prefixed BPE json loads");

    assert_eq!(tokenizer.encode_raw("ab"), vec![2]);

    let with_suffix = r###"{
      "model": {
        "type": "BPE",
        "continuing_subword_prefix": "##",
        "end_of_word_suffix": "</w>",
        "ignore_merges": true,
        "vocab": {"a": 0, "##b</w>": 1, "ab": 2, "ab</w>": 3},
        "merges": []
      }
    }"###;
    let tokenizer = from_json_bytes(with_suffix.as_bytes()).expect("prefixed BPE json loads");

    assert_eq!(tokenizer.encode_raw("ab"), vec![2]);
}
