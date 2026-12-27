use super::spec::Behavior;
use super::split::{split_digits, split_punctuation, split_regex};
use crate::core::byte_level::{byte_level_encode, byte_level_encode_into};
use crate::core::tokenizer::with_unicode_classes;

/// Where a `Split` stage's matches come from.
///
/// A `tokenizer.json` may carry, byte for byte, one of the expressions splintr
/// already has a direct scanner for — Qwen 3's file carries Qwen 2's, for
/// instance. Recognising that here is what lets a vocabulary loaded with
/// `from_json` take the same fast path as a bundled one; without it the scanners
/// only ever helped `from_pretrained`.
pub(super) enum SplitMatcher {
    Regex(Box<regexr::Regex>),
    Scanner {
        spans: crate::core::tokenizer::scanner::SpanScanner,
        /// The same partition, streamed. Present only where the scanner has a
        /// streaming form, and only usable for `Isolated` splits — the one
        /// behavior that keeps every segment, so nothing has to be held back to
        /// decide what to emit.
        stream: Option<crate::core::tokenizer::scanner::PieceScanner>,
    },
}

impl SplitMatcher {
    /// A matcher for `pattern`: the direct scanner when one has been proven
    /// against that exact expression, the compiled engine otherwise.
    ///
    /// The single place the choice is made, so every stage that splits by an
    /// expression gets it on the same terms.
    pub(super) fn compile(pattern: &str) -> Result<Self, crate::core::tokenizer::TokenizerError> {
        match crate::core::tokenizer::scanner::for_pattern(pattern) {
            Some(spans) => Ok(SplitMatcher::Scanner {
                spans,
                stream: crate::core::tokenizer::scanner::streaming_for_pattern(pattern),
            }),
            None => Ok(SplitMatcher::Regex(Box::new(
                regexr::RegexBuilder::new(&with_unicode_classes(pattern))
                    .jit(true)
                    .build()?,
            ))),
        }
    }

    /// This matcher's streaming form, when it has one.
    pub(super) fn stream(&self) -> Option<crate::core::tokenizer::scanner::PieceScanner> {
        match self {
            SplitMatcher::Scanner { stream, .. } => *stream,
            SplitMatcher::Regex(_) => None,
        }
    }

    /// Appends this matcher's spans over `piece`.
    pub(super) fn matches(&self, piece: &str, out: &mut Vec<(usize, usize)>) {
        match self {
            SplitMatcher::Scanner { spans, .. } => spans(piece, out),
            SplitMatcher::Regex(re) => {
                out.extend(re.find_iter(piece).map(|m| (m.start(), m.end())))
            }
        }
    }
}

/// A single pre-tokenizer stage.
pub(super) enum Stage {
    Split {
        matcher: SplitMatcher,
        behavior: Behavior,
        invert: bool,
    },
    /// GPT-2 byte-level: optionally split on the GPT-2 regex (pre-compiled), then
    /// byte-encode.
    ByteLevel { re: Option<SplitMatcher> },
    /// Split digit runs from the rest (optionally each digit individually).
    Digits { individual: bool },
    /// Split punctuation from the rest, honoring the HF delimiter behavior.
    Punctuation { behavior: Behavior },
    /// Split on whitespace, dropping it.
    WhitespaceSplit,
    /// GPT-2 word regex (pre-compiled) without byte-encoding.
    Whitespace { re: SplitMatcher },
    /// Several `Split` stages recognised as one composition and walked once.
    ///
    /// Emits the pieces the stages it replaces would have produced between
    /// them, so it stands in for all of them rather than feeding the next.
    Fused(for<'p> fn(&'p str, &mut dyn FnMut(&'p str))),
}
impl Stage {
    /// Whether this stage rewrites its input's content rather than only cutting
    /// it, and so cannot hand back subslices of what it was given.
    ///
    /// `ByteLevel` is the only one: it maps every byte to an alphabet
    /// character. Everything else partitions its input.
    pub(super) fn rewrites_content(&self) -> bool {
        matches!(self, Stage::ByteLevel { .. })
    }

    /// Cut `piece` into subslices of itself.
    ///
    /// # Panics
    /// Never called on a stage where [`Stage::rewrites_content`] is true; the
    /// pipeline switches to [`Stage::apply_owned`] at the first such stage.
    /// Pieces are handed to `out` as they are produced rather than collected,
    /// so a chain of cutting stages can be composed by nesting sinks and needs
    /// no buffer between them at all. `dyn` rather than a generic parameter
    /// because that composition is recursive over a slice whose length is only
    /// known at run time, which a monomorphized sink cannot express.
    pub(super) fn cut<'p>(&self, piece: &'p str, out: &mut dyn FnMut(&'p str)) {
        match self {
            Stage::Split {
                matcher,
                behavior,
                invert,
            } => split_regex(piece, matcher, *behavior, *invert, out),
            Stage::Digits { individual } => split_digits(piece, *individual, out),
            Stage::Punctuation { behavior } => split_punctuation(piece, *behavior, out),
            Stage::Fused(walk) => walk(piece, out),
            Stage::WhitespaceSplit => piece.split_whitespace().for_each(out),
            // What the expression skips is whitespace, and HuggingFace drops it.
            Stage::Whitespace { re } => split_regex(piece, re, Behavior::Removed, true, out),
            Stage::ByteLevel { .. } => {
                unreachable!("ByteLevel rewrites content and is driven through apply_owned")
            }
        }
    }

    /// Apply a trailing `ByteLevel` stage, handing each piece to `f` through one
    /// reusable buffer.
    ///
    /// The encoded piece is consumed by BPE and never stored, so nothing needs
    /// to own it. Only valid on `ByteLevel`, which is why it is separate from
    /// [`Stage::apply_owned`].
    pub(super) fn byte_level_for_each(
        &self,
        piece: &str,
        scratch: &mut String,
        f: &mut impl FnMut(&str),
    ) {
        let Stage::ByteLevel { re } = self else {
            unreachable!("byte_level_for_each is only called on a ByteLevel stage")
        };
        let mut emit = |raw: &str, scratch: &mut String| {
            scratch.clear();
            byte_level_encode_into(scratch, raw.as_bytes());
            if !scratch.is_empty() {
                f(scratch);
            }
        };
        match re {
            Some(re) => split_regex(piece, re, Behavior::Isolated, false, &mut |r| {
                emit(r, scratch)
            }),
            None => emit(piece, scratch),
        }
    }

    /// [`Stage::byte_level_for_each`] emitting the pieces **unmapped**.
    ///
    /// Same splitting, no ByteLevel encoding. The caller takes on the mapping,
    /// which lets it skip the mapping entirely for a piece whose raw bytes it
    /// can already resolve — see `Tokenizer::raw_encoder`. Only sound when this
    /// stage is the last one in the pipeline, since anything after it would
    /// otherwise be handed a piece in the wrong space; `PreTokenizer::emits_raw`
    /// is the guard, and the only caller checks it.
    pub(super) fn split_for_each<'p>(&self, piece: &'p str, f: &mut dyn FnMut(&'p str)) {
        let Stage::ByteLevel { re } = self else {
            unreachable!("split_for_each is only called on a ByteLevel stage")
        };
        match re {
            Some(re) => split_regex(piece, re, Behavior::Isolated, false, &mut |r| {
                if !r.is_empty() {
                    f(r);
                }
            }),
            None => {
                if !piece.is_empty() {
                    f(piece)
                }
            }
        }
    }

    /// Apply this stage, producing owned pieces.
    ///
    /// Used from the first content-rewriting stage onwards. Cutting stages
    /// still cut — they just have to copy out of a buffer the caller owns.
    pub(super) fn apply_owned(&self, piece: &str, out: &mut Vec<String>) {
        match self {
            Stage::ByteLevel { re } => match re {
                Some(re) => split_regex(piece, re, Behavior::Isolated, false, &mut |r| {
                    out.push(byte_level_encode(r.as_bytes()))
                }),
                None => out.push(byte_level_encode(piece.as_bytes())),
            },
            cutting => cutting.cut(piece, &mut |r| out.push(r.to_owned())),
        }
    }
}
