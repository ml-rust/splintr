use super::cache::ChunkCache;
use crate::core::added::AddedTokens;
use crate::core::bpe::{BytePairRanks, PairRanks};
use crate::core::decode_table::Decoder;
use crate::core::encoder::Encoder;
use crate::core::policy::{PolicyError, SpecialDecode, SpecialMode};
use crate::core::streaming::StreamingDecoder;
use crate::core::tokenize::{token_bytes_of, token_text_of, Tokenize, TokenizeError};
use rustc_hash::FxHashMap;
use std::sync::{Arc, OnceLock};

use super::backend::RegexBackend;
use super::error::TokenizerError;

/// Where a metaspace vocabulary's own tokens allow a chunk to be cut.
///
/// A metaspace pipeline can hand BPE a chunk spanning many words — Gemma hands
/// it the whole document, because its `Split` pre-tokenizer looks for the space
/// its own normalizer has already replaced. Merging that in one pass is the
/// expensive way to reach the same answer: cutting it at the start of each `▁`
/// run gives the words back, and the vocabulary can prove the cut changes
/// nothing.
///
/// The proof is short. A cut at a run start can only change an id if some token
/// spans it, and such a token must carry a `▁` that is neither its first
/// character nor part of its leading run. Most metaspace vocabularies have no
/// such token at all. Gemma has exactly one, `>▁</`, so its cuts are taken
/// everywhere except where that token would straddle one.
#[derive(Debug)]
pub(super) enum RunSplit {
    /// Not a metaspace vocabulary, or too many tokens span run starts for the
    /// per-cut check to be worth it. Never cut.
    Never,
    /// Cut at every `▁`-run start no [`Guard`] forbids.
    Allowed {
        guards: Box<[Guard]>,
        /// The byte immediately before a cut, for each guard — a one-byte
        /// filter that answers "no guard can apply here" without touching the
        /// list. All false when `guards` is empty, which is the common shape.
        preceded_by: Box<[bool; 256]>,
    },
}

/// One token that spans a `▁`-run start, and where.
#[derive(Debug)]
pub(super) struct Guard {
    /// The token's bytes.
    pub(super) token: Box<[u8]>,
    /// Offset of the run start inside it: a cut at position `p` is the one this
    /// token straddles when the token sits at `p - at`.
    pub(super) at: usize,
}

/// How a character the BPE merge vocabulary cannot represent is rendered.
///
/// HuggingFace resolves this **per character**, not through an all-or-nothing
/// 256-entry table: a character whose every byte has a `<0xNN>` entry is
/// emitted as those byte tokens, and otherwise the whole character collapses to
/// a single `model.unk_token` id. Either half may be missing — a vocabulary
/// with only some `<0xNN>` entries is a valid file, not a malformed one — so
/// both are optional here and a character neither half can render is dropped,
/// which is `byte_pair_encode_pieces_seeded`' behavior without any fallback at all.
///
/// An entirely empty `byte_ids` with a `Some(unk_id)` is the ordinary shape for
/// a `tokenizer.json` that declares `model.unk_token` without
/// `model.byte_fallback`: HuggingFace gates the `<0xNN>` branch on that flag but
/// never gates the unk branch on it.
#[derive(Clone, Debug)]
pub struct ByteFallback {
    /// Token id per byte value, `None` where the vocabulary declares no
    /// `<0xNN>` entry for that byte.
    pub(super) byte_ids: Box<[Option<u32>; 256]>,
    /// `model.unk_token`'s id, for a character the byte entries cannot cover.
    pub(super) unk_id: Option<u32>,
    /// `model.fuse_unk`: collapse a *run* of unk-resolved characters into a
    /// single unk id. Off by default, which is both HuggingFace's default for an
    /// absent field and the behavior this type had before the flag existed.
    ///
    /// The run is delimited by a **vocabulary** hit, not by a `<0xNN>` hit — the
    /// same asymmetry the un-fused path already reproduces (see `Tokenizer::bpe`).
    /// Measured against `tokenizers` 0.22.1 on a `{"<unk>": 0, "a": 1,
    /// "<0x7A>": 2, "b": 3, "ab": 4}` vocab with `unk_token: "<unk>"` and
    /// `byte_fallback: true`: `"xxzxx"` is `['<unk>', '<0x7A>', '<unk>',
    /// '<unk>', '<unk>']` under `fuse_unk: false` and `['<0x7A>', '<unk>']`
    /// under `fuse_unk: true` — one unk for the whole run, spanning the byte
    /// token — while `"xax"` is `['<unk>', 'a', '<unk>']` under both, because
    /// the vocabulary hit ends the run.
    pub(super) fuse_unk: bool,
    /// The inverse of `byte_ids`: fallback token id → the byte value it
    /// denotes, so decoding can render a `<0xNN>` id as that byte instead of
    /// its literal vocabulary spelling.
    ///
    /// Built once here rather than per decode call, and behind an `Arc` so every
    /// [`StreamingDecoder`](crate::StreamingDecoder) shares it instead of
    /// copying it. Resolving from this table — the tokenizer's OWN encode-side
    /// table — rather than from surfaces that merely look like `<0x..>` makes
    /// decode the exact inverse of what encode can emit, and cannot misfire on a
    /// vocabulary containing a literal token spelled `<0x41>`.
    ///
    /// A byte value with no entry contributes nothing. Two byte values sharing
    /// one id cannot arise from a well-formed vocabulary (the 256 `<0xNN>`
    /// spellings are distinct), and if one ever did, the higher byte value wins.
    id_bytes: Arc<FxHashMap<u32, u8>>,
}

impl ByteFallback {
    /// Build a fallback from a per-byte `<0xNN>` id table and an unk id.
    ///
    /// `fuse_unk` starts off; a vocabulary that declares `model.fuse_unk` turns
    /// it on with [`with_fuse_unk`](Self::with_fuse_unk).
    pub fn new(byte_ids: [Option<u32>; 256], unk_id: Option<u32>) -> Self {
        let id_bytes: FxHashMap<u32, u8> = byte_ids
            .iter()
            .enumerate()
            .filter_map(|(b, id)| id.map(|id| (id, b as u8)))
            .collect();
        Self {
            byte_ids: Box::new(byte_ids),
            unk_id,
            fuse_unk: false,
            id_bytes: Arc::new(id_bytes),
        }
    }

    /// Set `model.fuse_unk` — see the field's own documentation for the measured
    /// behavior it selects. Returns `self` for chaining.
    pub fn with_fuse_unk(mut self, fuse_unk: bool) -> Self {
        self.fuse_unk = fuse_unk;
        self
    }

    /// The token id → byte value table decoding resolves `<0xNN>` ids through.
    ///
    /// The `Arc` itself is handed out (not just a borrow) so an owned decode
    /// state can share the table rather than clone it.
    pub(crate) fn id_bytes(&self) -> &Arc<FxHashMap<u32, u8>> {
        &self.id_bytes
    }
}

/// High-performance BPE tokenizer with regexr backend (default) or PCRE2 (optional).
///
/// # Performance Characteristics
///
/// This tokenizer is optimized for high throughput across different workloads:
///
/// - **Single text encoding**: Uses sequential processing via [`Tokenizer::encode`].
///   Benchmarks show sequential is faster for texts up to ~1MB due to Rayon
///   thread pool overhead.
///
/// - **Batch encoding**: Uses Rayon parallelism via [`Tokenizer::encode_batch`].
///   Parallelizes across texts (not within a single text) - approximately
///   10-12x faster than tiktoken on the batch workloads
///   `benchmarks/benchmark_batch.py` runs. Absolute throughput depends on the
///   machine and on the version of the library being compared against; the
///   ratio is what carries across both.
///
/// - **Very large single texts (>1MB)**: Use [`Tokenizer::encode_rayon`] for texts larger
///   than ~1MB where Rayon parallelization within the text becomes beneficial.
///
/// # Regex Backend
///
/// By default, uses the `regexr` backend (pure Rust with JIT and SIMD support).
/// To use PCRE2 instead, enable the `pcre2` feature and call `.pcre2(true)`:
///
/// ```rust
/// use splintr::{from_pretrained, Backend};
///
/// // Default (regexr) — `from_pretrained` returns an `AnyTokenizer`; reach the
/// // concrete `Tokenizer` (needed for `.pcre2()`) through `into_backend()`.
/// let any = from_pretrained("cl100k_base")?;
/// let Backend::Bpe(tokenizer) = any.into_backend() else {
///     unreachable!("cl100k_base loads as a BPE backend");
/// };
///
/// // With PCRE2 (requires --features pcre2; without it this returns an error
/// // rather than switching backends).
/// match tokenizer.pcre2(true) {
///     Ok(_pcre2_tokenizer) => { /* now using the PCRE2 backend */ }
///     Err(_) => { /* `pcre2` feature not enabled at compile time */ }
/// }
/// # Ok::<(), splintr::TokenizerError>(())
/// ```
///
/// # Key Optimizations
///
/// - Regexr with JIT compilation and SIMD acceleration (default)
/// - Optional PCRE2 with JIT (industry-standard backend, via the `pcre2` feature)
/// - Rayon parallelism for batch encoding (across texts, not within)
/// - Linked-list BPE with a binary heap for merge selection (O(N log N))
/// - FxHashMap for fast lookups
/// - Aho-Corasick for fast multi-pattern special token matching
/// - LRU cache for frequently encoded chunks
/// - Optional ByteLevel encoding for GPT-2/Llama/DeepSeek style tokenizers
/// - Optional metaspace decoder for Mistral/Gemma style tokenizers (▁ → space)
pub struct Tokenizer {
    pub(super) encoder: Encoder,
    /// [`Tokenizer::encoder`] re-keyed by the RAW bytes each token stands for,
    /// for ByteLevel vocabularies only; `None` for every other kind.
    ///
    /// A ByteLevel vocabulary is keyed in ByteLevel space, so encoding a
    /// pre-token means mapping it there first — `' '` becomes `'Ġ'`, two UTF-8
    /// bytes — and 95% of pre-tokens begin with a space. Measured over
    /// WikiText, that mapping inflates the input 6.94 MB -> 8.31 MB and the
    /// same vocabulary loaded from a rank file retires 34% fewer instructions
    /// for byte-identical output.
    ///
    /// Most of that is avoidable, because 92.5% of pre-tokens are resolved by a
    /// single whole-piece vocabulary hit that never reaches the merge loop at
    /// all. Keyed by raw bytes, that hit needs no mapping: only the 7.5% that
    /// miss have to be mapped into ByteLevel space for the cache and BPE, which
    /// still operate there.
    ///
    /// `None` when any token fails to decode from ByteLevel — the table has to
    /// answer for the whole vocabulary or it would silently disagree with
    /// `encoder` on whatever it omitted.
    pub(super) raw_encoder: Option<Encoder>,
    /// Optional separate merge-priority map (bytes → merge rank). When present,
    /// BPE merges by this rank instead of by token id — required for HuggingFace
    /// BPE models whose ids don't follow merge order (e.g. RoBERTa). `None`
    /// means tiktoken-style (id doubles as merge rank).
    pub(super) merge_ranks: Option<Encoder>,
    /// Two-byte merge ranks of whichever map [`Tokenizer::bpe_into`] reads
    /// ranks from, indexed directly rather than hashed. Shared on clone: it is
    /// derived state, 256 KB of it, and never mutated after construction.
    pub(super) byte_pair_ranks: Arc<BytePairRanks>,
    /// The same merge ranks keyed by the ids of the pair rather than by the
    /// bytes it concatenates to, when the vocabulary can be addressed that way.
    /// This is what keeps a merge's cost independent of how long its operands
    /// have grown, which the byte-keyed tables above cannot be. Shared on clone
    /// for the same reason as those: derived, and never mutated after
    /// construction.
    pub(super) pair_ranks: Arc<OnceLock<Option<PairRanks>>>,
    /// Whether chunks stay in the input's own bytes — see
    /// [`Tokenizer::merges_raw`], which every chunk asks and which would
    /// otherwise reach through `pair_ranks` to answer.
    pub(super) raw_space: Arc<OnceLock<bool>>,
    /// Where a metaspace vocabulary's own tokens allow a chunk to be cut — see
    /// [`Tokenizer::marker_run_split`]. Proven from the vocabulary on first use,
    /// like `pair_ranks` above, so a load that never encodes never pays the
    /// scan.
    pub(super) metaspace_run_split: Arc<OnceLock<RunSplit>>,
    /// Behind an `Arc` so a clone — and every
    /// [`StreamingDecoder`](crate::StreamingDecoder) built from this tokenizer —
    /// shares the id→bytes table instead of copying a vocabulary-sized map.
    /// Immutable once built: no method mutates it after construction.
    pub(super) decoder: Arc<Decoder>,
    pub(super) special_tokens: FxHashMap<String, u32>,
    /// Behind an `Arc` for the same reason as [`Tokenizer::decoder`]: every
    /// decode — whole-sequence or streaming — captures the decode tables, and
    /// capturing must not copy them. Immutable once built.
    pub(super) special_tokens_decoder: Arc<FxHashMap<u32, String>>,
    /// Behind an `Arc` so cloning a tokenizer shares the compiled regex
    /// instead of recompiling it (and re-running JIT on the pcre2 backend).
    pub(super) regex: Arc<RegexBackend>,
    pub(super) pattern: String,
    /// Pre-tokenizer expressions applied AFTER [`Tokenizer::regex`], in order —
    /// llama.cpp's `regex_exprs` list beyond its first entry (see [`subdivide`]).
    ///
    /// Empty for a single-expression pre-tokenizer, which is every tiktoken-style
    /// vocabulary and the throughput-critical case; [`Tokenizer::split_chunks`]
    /// then runs the untouched single-regex path. Behind an `Arc` so cloning a
    /// tokenizer shares the compiled passes instead of recompiling them.
    pub(super) chain: Arc<[RegexBackend]>,
    /// Source expressions for [`Tokenizer::chain`], kept so switching backend or
    /// JIT recompiles the later passes the same way it recompiles the first.
    pub(super) chain_patterns: Arc<[String]>,
    /// Special-token matcher shared with the SentencePiece/SPM/WordPiece
    /// backends (see [`crate::core::added::AddedTokens`]) — leftmost-longest
    /// Aho-Corasick over `special_tokens`, `None` when it's empty.
    pub(super) special_matcher: Option<AddedTokens>,
    /// Keyed by the chunk bytes themselves (not a bare hash) so a hash
    /// collision cannot return another chunk's token ids — the `lru` crate
    /// hashes AND compares the key, making a wrong-chunk hit structurally
    /// impossible. FxHash stays as the hasher for throughput on this hot
    /// path; only the key type changed.
    pub(super) chunk_cache: ChunkCache,
    pub(super) use_byte_level: bool,
    /// BPE with a metaspace (▁) decoder — see [`Tokenizer::new_with_metaspace_decoder`].
    /// This is NOT SentencePiece (Unigram/Viterbi); for that use
    /// [`crate::core::sentencepiece::SentencePieceTokenizer`] or
    /// [`crate::core::spm::SpmTokenizer`].
    pub(super) use_metaspace_decoder: bool,
    /// `Metaspace.split`: whether the node splits its input on the replacement
    /// character, or hands the model one piece covering the whole text.
    ///
    /// HuggingFace defaults it to true, and so does this. Mistral's
    /// `tokenizer.json` sets it to false, which is not a performance hint — with
    /// no split, a merge may cross what would otherwise be a piece boundary, and
    /// the ids genuinely differ.
    pub(super) metaspace_split: bool,
    /// `Metaspace.prepend_scheme`: WHICH splits of one sequence get the leading
    /// marker, as opposed to `add_prefix_space`, which says whether there is one
    /// to place at all. Read only by the metaspace fork.
    ///
    /// `PrependScheme::First` by default, which is what this backend did before
    /// the field existed and what mistral-7b-v0.3 states; the `tokenizer.json`
    /// loader states whichever the file names.
    pub(super) metaspace_prepend: crate::core::metaspace::PrependScheme,
    /// Prepend a space to input before tokenizing (HF ByteLevel `add_prefix_space`).
    pub(super) add_prefix_space: bool,
    /// Optional multi-stage pre-tokenizer pipeline (HF `pre_tokenizer` graphs
    /// beyond a single regex, e.g. Digits/Punctuation/Sequence). When set, it
    /// produces the (already byte-level-encoded) chunks instead of the regex.
    pub(super) pre_tokenizer: Option<std::sync::Arc<crate::core::pretokenizer::PreTokenizer>>,
    /// When true, `encode` first matches `special_tokens` (HF always recognizes
    /// added tokens in the input).
    pub(super) match_added_tokens: bool,
    /// Ids of `special=true` added tokens to drop on decode (HF default
    /// skip_special_tokens=true). Non-special added tokens are still rendered.
    /// Behind an `Arc` so capturing the decode tables never copies it.
    pub(super) special_decode_ids: Arc<rustc_hash::FxHashSet<u32>>,
    /// Optional text normalizer (HF `normalizer`, e.g. NFC) applied to content
    /// before splitting. Applied per content gap, never to special-token matches.
    pub(super) normalizer: Option<std::sync::Arc<crate::core::normalizer::Normalizer>>,
    pub(super) cache_size: usize,
    pub(super) use_jit: bool,
    pub(super) use_pcre2: bool,
    /// `<0xNN>`/`<unk>` resolution for a piece the merge cannot represent, so
    /// it is emitted through those ids instead of being dropped. `None` when
    /// the vocabulary declares no byte fallback — every ByteLevel BPE model,
    /// which has full alphabet coverage and needs none.
    pub(super) byte_fallback: Option<ByteFallback>,
    /// `model.end_of_word_suffix`: the marker a BPE model appends to the LAST
    /// symbol of every word before merging, so a word-final piece is a different
    /// vocabulary entry from the same piece mid-word.
    ///
    /// CLIP's `</w>` is the only one in the surveyed corpus. It changes what BPE
    /// starts from, and therefore what the whole-chunk lookup may answer: `hello`
    /// is `hello</w>` (3306) there, never `hello` (12887), which is a *mid-word*
    /// spelling no complete word can reach. See
    /// [`Tokenizer::encode_suffixed_bytes_into`].
    ///
    /// Behind an `Arc` so a clone shares it; immutable once built.
    pub(super) end_of_word_suffix: Option<Arc<str>>,
    /// `model.continuing_subword_prefix`: the marker a BPE model prepends to
    /// every symbol after the first before merging.
    ///
    /// A word `abc` with `##` is seeded as `a`, `##b`, `##c`, so a continuation
    /// piece is distinct from the same spelling at a word boundary.
    pub(super) continuing_subword_prefix: Option<Arc<str>>,
    /// `model.ignore_merges`: a vocabulary hit for the whole pre-token wins
    /// before BPE applies its boundary markers.
    pub(super) ignore_merges: bool,
}

impl Clone for Tokenizer {
    fn clone(&self) -> Self {
        // The compiled regex is immutable once built (every backend/JIT toggle
        // replaces the `Arc` rather than mutating through it), so a clone
        // shares it instead of recompiling — and, on the pcre2 path, re-JITing.
        let regex = Arc::clone(&self.regex);

        // Create a new empty cache (caches are not shared).
        let chunk_cache = ChunkCache::new(self.cache_size);

        // Clone the already-built matcher directly: `AddedTokens` is `Clone`,
        // rebuilding here would mean this infallible `Clone` impl would need to
        // swallow a hypothetical build failure (or panic on it), and it's
        // strictly cheaper to clone the automaton than to rebuild it.
        let special_matcher = self.special_matcher.clone();

        Self {
            encoder: self.encoder.clone(),
            raw_encoder: self.raw_encoder.clone(),
            merge_ranks: self.merge_ranks.clone(),
            byte_pair_ranks: Arc::clone(&self.byte_pair_ranks),
            pair_ranks: Arc::clone(&self.pair_ranks),
            raw_space: Arc::clone(&self.raw_space),
            metaspace_run_split: Arc::clone(&self.metaspace_run_split),
            // Immutable once built, so the clone shares the table rather than
            // duplicating it (the same reasoning as the compiled regex above).
            decoder: Arc::clone(&self.decoder),
            special_tokens: self.special_tokens.clone(),
            // Immutable once built, so the clone shares the table (as `decoder`
            // above does) rather than duplicating it.
            special_tokens_decoder: Arc::clone(&self.special_tokens_decoder),
            regex,
            pattern: self.pattern.clone(),
            // The later passes are immutable once compiled, so a clone shares
            // them rather than repeating the (fallible) compilation.
            chain: Arc::clone(&self.chain),
            chain_patterns: Arc::clone(&self.chain_patterns),
            special_matcher,
            chunk_cache,
            use_byte_level: self.use_byte_level,
            use_metaspace_decoder: self.use_metaspace_decoder,
            metaspace_split: self.metaspace_split,
            metaspace_prepend: self.metaspace_prepend,
            add_prefix_space: self.add_prefix_space,
            pre_tokenizer: self.pre_tokenizer.clone(),
            match_added_tokens: self.match_added_tokens,
            special_decode_ids: Arc::clone(&self.special_decode_ids),
            normalizer: self.normalizer.clone(),
            cache_size: self.cache_size,
            use_jit: self.use_jit,
            use_pcre2: self.use_pcre2,
            byte_fallback: self.byte_fallback.clone(),
            end_of_word_suffix: self.end_of_word_suffix.clone(),
            continuing_subword_prefix: self.continuing_subword_prefix.clone(),
            ignore_merges: self.ignore_merges,
        }
    }
}

impl crate::core::tokenize::Tokenize for Tokenizer {
    fn encode(&self, text: &str) -> Vec<u32> {
        self.encode(text)
    }

    fn encode_with(&self, text: &str, mode: &SpecialMode<'_>) -> Result<Vec<u32>, PolicyError> {
        self.encode_with(text, mode)
    }

    fn decode(&self, ids: &[u32]) -> Result<String, crate::core::tokenize::TokenizeError> {
        self.decode(ids).map_err(|e| match e {
            TokenizerError::Utf8Error => crate::core::tokenize::TokenizeError::Utf8Error,
            TokenizerError::InvalidTokenId(id) => {
                crate::core::tokenize::TokenizeError::InvalidTokenId(id)
            }
            other => crate::core::tokenize::TokenizeError::Other(other.to_string()),
        })
    }

    /// The inherent [`decode_with`](Tokenizer::decode_with), which
    /// [`decode`](Tokenizer::decode) is itself a mode of, so all three agree by
    /// construction.
    fn decode_with(
        &self,
        ids: &[u32],
        specials: SpecialDecode,
    ) -> Result<String, crate::core::tokenize::TokenizeError> {
        self.decode_with(ids, specials).map_err(|e| match e {
            TokenizerError::Utf8Error => crate::core::tokenize::TokenizeError::Utf8Error,
            TokenizerError::InvalidTokenId(id) => {
                crate::core::tokenize::TokenizeError::InvalidTokenId(id)
            }
            other => crate::core::tokenize::TokenizeError::Other(other.to_string()),
        })
    }

    /// Skips unknown ids and substitutes U+FFFD — the inherent
    /// [`decode_lossy`](Tokenizer::decode_lossy), so the trait and the type can
    /// never disagree about what a sequence decodes to.
    fn decode_lossy(&self, ids: &[u32]) -> String {
        Tokenizer::decode_lossy(self, ids)
    }

    /// This backend never refuses to stream — the inherent
    /// [`streaming_decoder`](Tokenizer::streaming_decoder), wrapped in the `Ok`
    /// the trait's shape needs for [`AnyTokenizer`](crate::AnyTokenizer)'s sake.
    fn streaming_decoder(&self) -> Result<StreamingDecoder, TokenizeError> {
        Ok(Tokenizer::streaming_decoder(self))
    }

    /// The inherent [`streaming_decoder_with`](Tokenizer::streaming_decoder_with),
    /// infallible here for the same reason its default-mode sibling is.
    fn streaming_decoder_with(
        &self,
        specials: SpecialDecode,
    ) -> Result<StreamingDecoder, TokenizeError> {
        Ok(Tokenizer::streaming_decoder_with(self, specials))
    }

    fn decode_token_bytes(&self, id: u32) -> Result<Vec<u8>, TokenizeError> {
        // Rendered through the very rules `decode` and `decode_bytes` render
        // through, so a per-id answer cannot drift from the sequence they emit.
        let state = self.decode_state();
        token_bytes_of(state.render(), id)
    }

    fn decode_token(&self, id: u32) -> Result<String, TokenizeError> {
        token_text_of(<Tokenizer as Tokenize>::decode_token_bytes(self, id)?)
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size()
    }
}

impl Tokenizer {
    /// The raw surface string of a token id (the vocab key, byte-level-encoded for
    /// byte-level vocabs), or the special-token text. Used to drive a
    /// configuration-declared decoder pipeline.
    pub fn token_surface(&self, id: u32) -> Option<String> {
        if let Some(bytes) = self.decoder.get(id) {
            Some(String::from_utf8_lossy(bytes).into_owned())
        } else {
            self.special_tokens_decoder.get(&id).cloned()
        }
    }

    /// Get the vocabulary size (number of tokens).
    ///
    /// Returns the vocabulary size (total number of token IDs, including special tokens).
    /// This returns max_token_id + 1, representing the full vocabulary range.
    pub fn vocab_size(&self) -> usize {
        // Find the maximum token ID across both decoder and special tokens
        let max_decoder_id = self.decoder.max_id().unwrap_or(0);
        let max_special_id = self.special_tokens.values().max().copied().unwrap_or(0);
        let max_id = max_decoder_id.max(max_special_id);

        // vocab_size is max_id + 1 (total slots from 0 to max_id inclusive)
        (max_id + 1) as usize
    }

    /// Get the encoder map (token bytes -> ID).
    pub fn encoder(&self) -> &Encoder {
        &self.encoder
    }

    /// Get the decoder map (token ID -> bytes).
    pub fn decoder(&self) -> &Decoder {
        // The sharing is an implementation detail: callers still see the map.
        self.decoder.as_ref()
    }

    /// Get the special tokens map.
    pub fn special_tokens(&self) -> &FxHashMap<String, u32> {
        &self.special_tokens
    }

    /// Get the special tokens decoder map.
    pub fn special_tokens_decoder(&self) -> &FxHashMap<u32, String> {
        // The sharing is an implementation detail: callers still see the map.
        self.special_tokens_decoder.as_ref()
    }

    /// Clear the encoding cache.
    pub fn clear_cache(&self) {
        self.chunk_cache.clear();
    }

    /// Get the current cache size.
    pub fn cache_len(&self) -> usize {
        self.chunk_cache.len()
    }

    /// Whether this tokenizer has a [`ByteFallback`] configured, so a piece the
    /// BPE merge cannot represent is emitted through its `<0xNN>`/`<unk>` ids
    /// instead of being dropped.
    pub fn has_byte_fallback(&self) -> bool {
        self.byte_fallback.is_some()
    }
}
