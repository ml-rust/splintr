//! BPE over words whose symbols carry HuggingFace boundary markers.

use super::super::types::Tokenizer;
use crate::core::bpe::{byte_pair_encode_pieces_presegmented, Piece, Seed};

impl Tokenizer {
    /// Encode one chunk of a vocabulary that declares a word-final suffix, a
    /// continuing-subword prefix, or both.
    ///
    /// HuggingFace's `BPE::merge_word` builds a word one character at a time,
    /// decorating the continuation symbols and the final symbol before any
    /// merge runs. That makes a continuation or word-final piece distinct from
    /// the same spelling at a word boundary.
    ///
    /// That is why this runs where it does — ahead of the whole-chunk vocabulary
    /// probe rather than inside the merge. The probe answers first for any chunk
    /// the vocabulary contains, and for a suffixed model its answer would be
    /// exactly that unreachable mid-word spelling.
    ///
    /// `bytes` must already be in the space the vocabulary is keyed in (see
    /// [`Tokenizer::encode_chunk_into`]).
    ///
    /// Input that is not valid UTF-8 has no character boundaries to decorate,
    /// so it takes the unmarked path.
    pub(super) fn encode_marked_bytes_into(
        &self,
        bytes: &[u8],
        prefix: Option<&str>,
        suffix: Option<&str>,
        out: &mut Vec<u32>,
    ) {
        let Ok(text) = std::str::from_utf8(bytes) else {
            return self.encode_unsuffixed_bytes_into(bytes, out);
        };
        if text.is_empty() {
            return;
        }

        crate::core::scratch::with_text(|buf| {
            buf.push_str(text);
            let mut seeds = Vec::with_capacity(text.chars().count());
            for (index, (start, c)) in text.char_indices().enumerate() {
                let is_last = start + c.len_utf8() == text.len();
                seeds.push(Seed {
                    start,
                    len: c.len_utf8(),
                    // The prefix changes the vocabulary lookup for the seed,
                    // not its surface in a merged result: `a` + `##b` becomes
                    // `ab`, not `a##b`. Preserve the raw surface in `buf` so
                    // the merge ranks read the same result spelling HuggingFace
                    // records, while the seed id supplies the prefixed entry.
                    id: (index != 0)
                        .then(|| {
                            prefix.and_then(|prefix| {
                                crate::core::scratch::with_text(|symbol| {
                                    symbol.push_str(prefix);
                                    symbol.push(c);
                                    if is_last {
                                        if let Some(suffix) = suffix {
                                            symbol.push_str(suffix);
                                        }
                                    }
                                    self.chunk_encoder().get(symbol.as_bytes())
                                })
                            })
                        })
                        .flatten(),
                    force_id: index != 0 && prefix.is_some(),
                });
            }
            if let Some(suffix) = suffix {
                buf.push_str(suffix);
                if let Some(last) = seeds.last_mut() {
                    last.len += suffix.len();
                }
            }
            let marked = buf.as_bytes();

            // The same cache protocol every other chunk takes — whole-chunk
            // vocabulary hit, then cache, then merge, then record — asked of the
            // marked form throughout, which is the only form this vocabulary
            // answers about. Keying the cache on it too keeps the two questions
            // about one chunk keyed alike.
            let hash = crate::core::encoder::Encoder::hash_of(marked);
            // `ignore_merges` asks the vocabulary about the unmarked pre-token
            // before BPE decorates its symbols. This must precede both the
            // continuation prefix and the word-final suffix.
            if self.ignore_merges {
                if let Some(id) = self.chunk_encoder().get(text.as_bytes()) {
                    out.push(id);
                    return;
                }
            }
            // A suffix-only vocabulary has passed the loader's reachability
            // filter, so this remains the existing fast path. With a continuing
            // prefix, a raw entry can look like a marked whole word while being
            // unreachable from its prefixed seeds; only BPE may answer there.
            if prefix.is_none() {
                if let Some(id) = self.chunk_encoder().get_with_hash(marked, hash) {
                    out.push(id);
                    return;
                }
            }
            if self.chunk_cache.extend_into(hash, marked, out) {
                return;
            }

            let start = out.len();
            self.bpe_marked_into(marked, &seeds, out);
            self.chunk_cache.put(hash, marked, &out[start..]);
        })
    }

    /// Merge a marked word from the symbols its boundary markers define.
    ///
    /// The segmentation is the caller's, not one the merge could derive:
    /// `##o</w>` is one symbol of eight bytes, and nothing about the buffer says
    /// where that symbol begins — hence [`byte_pair_encode_pieces_presegmented`],
    /// the same entry point HuggingFace's byte-fallback order uses for the same
    /// reason.
    ///
    /// Continuation seeds resolve through their decorated spelling but merge
    /// with their raw surface. A symbol the vocabulary does not have is
    /// dropped, which is this crate's contract for every vocabulary that
    /// declares no byte fallback.
    fn bpe_marked_into(&self, marked: &[u8], seeds: &[Seed], out: &mut Vec<u32>) {
        let pieces =
            byte_pair_encode_pieces_presegmented(marked, seeds, self.rank_lookup(), &self.encoder);
        out.reserve(pieces.len());
        out.extend(pieces.into_iter().filter_map(|piece| match piece {
            Piece::Token(id) => Some(id),
            Piece::Unresolved { .. } => None,
        }));
    }
}
