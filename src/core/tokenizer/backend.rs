use regexr::{Regex as RegexrRegex, RegexBuilder};

#[cfg(feature = "pcre2")]
use pcre2::bytes::Regex as Pcre2Regex;

use super::error::TokenizerError;

/// Regex backend enum for switching between regexr (default) and PCRE2 (optional)
pub(super) enum RegexBackend {
    Regexr(Box<RegexrRegex>),
    /// A bundled pre-tokenizer expression, split by [`super::scanner`] rather
    /// than by the engine. The expression is not compiled at all on this path,
    /// which also takes it off the tokenizer's load time; the scanner's
    /// differential test compiles it separately and holds the two to the same
    /// spans.
    Scanner(super::scanner::SpanScanner),
    #[cfg(feature = "pcre2")]
    Pcre2(Pcre2Regex),
}

impl RegexBackend {
    /// Find all matches in the given text, returning (start, end) byte offsets
    ///
    /// Allocates the vector it returns. [`RegexBackend::find_into`] is the form
    /// the encode path uses, so that the vector can outlive the call and be
    /// reused; this one remains for callers that genuinely want an owned list.
    pub(super) fn find_iter(&self, text: &str) -> Vec<(usize, usize)> {
        let mut out = Vec::with_capacity(crate::core::pretokenizer::estimated_pieces(text));
        self.find_into(text, &mut out);
        out
    }

    /// [`RegexBackend::find_iter`] appending into a caller-owned buffer.
    pub(super) fn find_into(&self, text: &str, out: &mut Vec<(usize, usize)>) {
        match self {
            RegexBackend::Scanner(scan) => {
                // Sized up front rather than grown from empty. A ~110 byte text
                // produces ~25 spans, so an empty `Vec` reallocated four or five
                // times per call — and on macOS's xzone allocator a `realloc`
                // is a fresh allocation plus a `memmove` plus a free, not an
                // in-place extension the way glibc usually manages. Sampled on
                // an M1, that growth was 25% of single-text encode time.
                //
                // A reused buffer is already large enough and this is then a
                // no-op, which is the case the encode path is in.
                out.reserve(crate::core::pretokenizer::estimated_pieces(text));
                scan(text, out);
            }
            RegexBackend::Regexr(regex) => {
                out.extend(regex.find_iter(text).map(|m| (m.start(), m.end())))
            }
            #[cfg(feature = "pcre2")]
            RegexBackend::Pcre2(regex) => out.extend(
                regex
                    .find_iter(text.as_bytes())
                    .filter_map(|m| m.ok())
                    .map(|m| (m.start(), m.end())),
            ),
        }
    }
}

/// `pattern` with `\w`, `\d` and `\b` in their Unicode meaning, which is how
/// HuggingFace's and tiktoken's engines read them and regexr does not unless told.
pub(crate) fn with_unicode_classes(pattern: &str) -> String {
    format!("(?u){pattern}")
}

/// Compile one pre-tokenizer expression on the selected backend.
///
/// The single place that knows how each backend is configured (PCRE2 needs
/// `utf`+`ucp` to give `\p{…}` and `\s` their Unicode meanings), so a chained
/// pre-tokenizer's later passes are compiled exactly like its first one.
pub(super) fn compile_pattern(
    pattern: &str,
    use_pcre2: bool,
    use_jit: bool,
) -> Result<RegexBackend, TokenizerError> {
    #[cfg(feature = "pcre2")]
    if use_pcre2 {
        let mut regex_builder = pcre2::bytes::RegexBuilder::new();
        if use_jit {
            regex_builder.jit_if_available(true);
        }
        regex_builder.utf(true);
        regex_builder.ucp(true);
        let pattern = for_pcre2(pattern);
        return Ok(RegexBackend::Pcre2(regex_builder.build(&pattern)?));
    }
    #[cfg(not(feature = "pcre2"))]
    let _ = use_pcre2;

    // Matched on exact expression text, so a caller passing a *different*
    // expression that merely looks similar keeps the engine: each scanner is
    // only proven equivalent to the one string it is paired with here, and that
    // pairing is what the differential test checks.
    //
    // DeepSeek's first two passes stay on the engine. They are single runs
    // rather than alternations, so the engine has little to do and a scanner
    // would win little.
    if let Some(scan) = super::scanner::for_pattern(pattern) {
        return Ok(RegexBackend::Scanner(scan));
    }

    let regex = RegexBuilder::new(&with_unicode_classes(pattern))
        .jit(use_jit)
        .build()?;
    Ok(RegexBackend::Regexr(Box::new(regex)))
}

/// `pattern` with the syntax PCRE2 reads differently spelled its way.
///
/// PCRE2 has no class intersection: it reads the `&&[` in `[\p{Lu}&&[^\p{Han}]]`
/// as members of the class and the last `]` as a literal, which then matches
/// nothing. Such a class becomes a class behind a lookahead for each other side.
/// Its `\s` also matches U+180E, which Unicode took out of the spaces in 6.3, so
/// `\s` is named by its property. And its `\p{Han}` takes in every character used
/// with Han, such as `。`, unless it is asked for the script alone.
#[cfg(feature = "pcre2")]
fn for_pcre2(pattern: &str) -> String {
    let mut out = String::with_capacity(pattern.len() + 32);
    let mut chars = pattern.chars();
    while let Some(c) = chars.next() {
        match c {
            '\\' => push_escape(&mut out, &mut chars),
            '[' => push_class(&mut out, &mut chars),
            _ => out.push(c),
        }
    }
    out
}

#[cfg(feature = "pcre2")]
fn push_escape(out: &mut String, chars: &mut std::str::Chars<'_>) {
    match chars.next() {
        Some(p @ ('p' | 'P')) => {
            let name = chars
                .as_str()
                .strip_prefix('{')
                .and_then(|s| s.split_once('}'));
            // Only a script compiles with this prefix.
            let script = name.map(|(name, _)| format!("{{sc:{name}}}"));
            match script.filter(|s| Pcre2Regex::new(&format!(r"\p{s}")).is_ok()) {
                Some(script) => {
                    out.extend(['\\', p]);
                    out.push_str(&script);
                    chars.find(|&c| c == '}');
                }
                None => out.extend(['\\', p]),
            }
        }
        Some('s') => out.push_str(r"\p{White_Space}"),
        Some('S') => out.push_str(r"\P{White_Space}"),
        Some(c) => out.extend(['\\', c]),
        None => out.push('\\'),
    }
}

/// Copy one class whose `[` has been read, up to and with its `]`.
#[cfg(feature = "pcre2")]
fn push_class(out: &mut String, chars: &mut std::str::Chars<'_>) {
    let negated = chars.as_str().starts_with('^');
    if negated {
        chars.next();
    }
    let mut sides = vec![String::new()];
    let mut depth = 0;
    // A `]` in the first place is a member.
    let mut first = true;
    while let Some(c) = chars.next() {
        let next_is = |want| chars.as_str().starts_with(want);
        let intersects = c == '&' && depth == 0 && next_is('&');
        let Some(side) = sides.last_mut() else { break };
        match c {
            '\\' => push_escape(side, chars),
            '&' if intersects => {
                chars.next();
                sides.push(String::new());
            }
            '[' => {
                depth += 1;
                side.push(c);
            }
            ']' if depth == 0 && !first => break,
            ']' => {
                depth = i32::max(depth - 1, 0);
                side.push(c);
            }
            _ => side.push(c),
        }
        first = false;
    }
    let caret = if negated { "^" } else { "" };
    if let [side] = sides.as_slice() {
        out.extend(["[", caret, side, "]"]);
        return;
    }
    // A side is one bracketed class, or bare members that need brackets.
    let class = |side: &String| match side.starts_with('[') && side.ends_with(']') {
        true => side.clone(),
        false => format!("[{side}]"),
    };
    let mut both = String::new();
    for side in &sides[1..] {
        both.extend(["(?=", &class(side), ")"]);
    }
    both.push_str(&class(&sides[0]));
    if negated {
        out.extend(["(?:(?!", &both, r")[\x{0}-\x{10FFFF}])"]);
    } else {
        out.extend(["(?:", &both, ")"]);
    }
}

/// One pass of llama.cpp's `unicode_regex_split` (`unicode.cpp:990-1088`).
///
/// Every span produced by the previous pass is re-matched **independently** —
/// the expression sees only that span's text, so `^`, `$` and lookaround treat
/// the span's edges as the edges of the world — and each span is replaced by the
/// ordered sequence of its matches AND the gaps between them
/// (`unicode_regex_split_stl`, `unicode.cpp:486-505`: an unmatched prefix is
/// emitted before every match, and any unmatched tail after the last one).
///
/// So a later expression NEVER re-examines the whole text and never merges
/// anything: it can only cut existing pieces finer. Nothing is exempted from a
/// later pass either — a gap left by pass 1 is an ordinary span that pass 2
/// subdivides like any other. That is why a list of N expressions is not the
/// alternation of those N expressions.
pub(super) fn subdivide(
    re: &RegexBackend,
    text: &str,
    spans: &[(usize, usize)],
) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity(spans.len());
    for &(span_start, span_end) in spans {
        let Some(piece) = text.get(span_start..span_end) else {
            continue;
        };
        let mut last = 0;
        for (start, end) in re.find_iter(piece) {
            if start > last {
                out.push((span_start + last, span_start + start));
            }
            // A zero-width match would emit an empty piece upstream too; it
            // carries no bytes, so it is simply not recorded.
            if end > start {
                out.push((span_start + start, span_start + end));
            }
            last = end;
        }
        if last < piece.len() {
            out.push((span_start + last, span_end));
        }
    }
    out
}
