//! Native monospace syntax-highlighted code card renderer with line focus and badges.

use crate::media::RgbaBuffer;
use crate::timeline::{CodeBadge, LineRange};
use ab_glyph::{Font, FontRef, PxScale, ScaleFont};
use std::fs;
use std::path::Path;

/// Syntax token categories produced by the pure-Rust code lexer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenKind {
    Comment,
    String,
    Number,
    Keyword,
    Type,
    Macro,
    Function,
    Operator,
    Plain,
}

/// A syntax-highlighted token slice within a single source line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Token {
    pub kind: TokenKind,
    pub text: String,
}

/// Color palette for a code card window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CodeTheme {
    pub name: &'static str,
    pub bg: [u8; 3],
    pub chrome_bg: [u8; 3],
    pub border: [u8; 3],
    pub title_fg: [u8; 3],
    pub line_num_fg: [u8; 3],
    pub focus_bg: [u8; 4],
    pub focus_accent: [u8; 3],
    pub default_badge_bg: [u8; 3],
    pub comment: [u8; 3],
    pub string: [u8; 3],
    pub number: [u8; 3],
    pub keyword: [u8; 3],
    pub ty: [u8; 3],
    pub mac: [u8; 3],
    pub function: [u8; 3],
    pub operator: [u8; 3],
    pub plain: [u8; 3],
}

impl CodeTheme {
    /// Resolve a theme by name (`tokyo_night` [default], `dracula`, `github_dark`, `light`).
    pub fn from_name(name: Option<&str>) -> Self {
        match name.unwrap_or("tokyo_night").to_ascii_lowercase().as_str() {
            "dracula" => Self {
                name: "dracula",
                bg: [40, 42, 54],
                chrome_bg: [33, 34, 44],
                border: [68, 71, 90],
                title_fg: [248, 248, 242],
                line_num_fg: [98, 114, 164],
                focus_bg: [68, 71, 90, 110],
                focus_accent: [189, 147, 249],
                default_badge_bg: [255, 121, 198],
                comment: [98, 114, 164],
                string: [241, 250, 140],
                number: [189, 147, 249],
                keyword: [255, 121, 198],
                ty: [139, 233, 253],
                mac: [80, 250, 123],
                function: [80, 250, 123],
                operator: [255, 121, 198],
                plain: [248, 248, 242],
            },
            "github_dark" => Self {
                name: "github_dark",
                bg: [13, 17, 23],
                chrome_bg: [22, 27, 34],
                border: [48, 54, 61],
                title_fg: [230, 237, 243],
                line_num_fg: [110, 118, 129],
                focus_bg: [56, 139, 253, 55],
                focus_accent: [88, 166, 255],
                default_badge_bg: [88, 166, 255],
                comment: [139, 148, 158],
                string: [165, 214, 255],
                number: [121, 192, 255],
                keyword: [255, 123, 114],
                ty: [255, 166, 87],
                mac: [210, 168, 255],
                function: [210, 168, 255],
                operator: [255, 123, 114],
                plain: [230, 237, 243],
            },
            "light" => Self {
                name: "light",
                bg: [248, 250, 252],
                chrome_bg: [235, 239, 245],
                border: [203, 213, 225],
                title_fg: [30, 41, 59],
                line_num_fg: [148, 163, 184],
                focus_bg: [59, 130, 246, 36],
                focus_accent: [37, 99, 235],
                default_badge_bg: [37, 99, 235],
                comment: [100, 116, 139],
                string: [22, 163, 74],
                number: [217, 119, 6],
                keyword: [147, 51, 234],
                ty: [2, 132, 199],
                mac: [225, 29, 72],
                function: [37, 99, 235],
                operator: [71, 85, 105],
                plain: [15, 23, 42],
            },
            _ => Self {
                name: "tokyo_night",
                bg: [26, 27, 38],
                chrome_bg: [22, 22, 30],
                border: [47, 51, 77],
                title_fg: [192, 202, 245],
                line_num_fg: [86, 95, 137],
                focus_bg: [61, 89, 161, 85],
                focus_accent: [122, 162, 247],
                default_badge_bg: [122, 162, 247],
                comment: [86, 95, 137],
                string: [158, 206, 106],
                number: [255, 158, 100],
                keyword: [187, 154, 247],
                ty: [42, 195, 222],
                mac: [247, 118, 142],
                function: [122, 162, 247],
                operator: [137, 221, 255],
                plain: [192, 202, 245],
            },
        }
    }

    pub fn token_color(&self, kind: TokenKind) -> [u8; 3] {
        match kind {
            TokenKind::Comment => self.comment,
            TokenKind::String => self.string,
            TokenKind::Number => self.number,
            TokenKind::Keyword => self.keyword,
            TokenKind::Type => self.ty,
            TokenKind::Macro => self.mac,
            TokenKind::Function => self.function,
            TokenKind::Operator => self.operator,
            TokenKind::Plain => self.plain,
        }
    }
}

/// Parameters required to render a code card to an `RgbaBuffer`.
#[derive(Debug, Clone)]
pub struct CodeCardSpec<'a> {
    pub code: &'a str,
    pub language: &'a str,
    pub title: Option<&'a str>,
    pub theme: Option<&'a str>,
    pub font_path: Option<&'a Path>,
    pub font_size: f32,
    pub line_numbers: bool,
    pub start_line: u32,
    pub focus_lines: &'a [LineRange],
    pub dim_opacity: f32,
    pub badges: &'a [CodeBadge],
    pub border_radius: f32,
    pub padding: f32,
    pub scroll_y: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Lang {
    Rust,
    TsJs,
    Python,
    Wgsl,
    Json,
    Bash,
    Generic,
}

impl Lang {
    fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "rust" | "rs" => Self::Rust,
            "ts" | "tsx" | "js" | "jsx" | "typescript" | "javascript" => Self::TsJs,
            "python" | "py" => Self::Python,
            "wgsl" => Self::Wgsl,
            "json" => Self::Json,
            "bash" | "sh" | "zsh" | "shell" => Self::Bash,
            _ => Self::Generic,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MultiLineStr {
    TripleDouble,
    TripleSingle,
    Backtick,
    RustRaw(usize),
}

#[derive(Default)]
struct LexerState {
    block_comment_depth: usize,
    multiline_str: Option<MultiLineStr>,
}

/// Tokenize source code into per-line syntax token lists.
pub fn tokenize_lines(code: &str, language: &str) -> Vec<Vec<Token>> {
    let lang = Lang::parse(language);
    let mut result = Vec::new();
    let mut state = LexerState::default();

    for raw_line in code.split('\n') {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        let tokens = tokenize_single_line(line, lang, &mut state);
        result.push(tokens);
    }
    if result.is_empty() {
        result.push(Vec::new());
    }
    result
}

fn match_raw_closing(chars: &[char], idx: usize, hashes: usize) -> Option<usize> {
    if chars.get(idx) != Some(&'"') {
        return None;
    }
    if idx + 1 + hashes > chars.len() {
        return None;
    }
    for k in 0..hashes {
        if chars[idx + 1 + k] != '#' {
            return None;
        }
    }
    Some(idx + 1 + hashes)
}

fn tokenize_single_line(line: &str, lang: Lang, state: &mut LexerState) -> Vec<Token> {
    let mut tokens = Vec::new();
    let chars: Vec<char> = line.chars().collect();
    let n = chars.len();
    let mut i = 0usize;
    let nested_comments = matches!(lang, Lang::Rust | Lang::Wgsl);

    while i < n {
        if state.block_comment_depth > 0 {
            let start = i;
            while i < n {
                if nested_comments && chars[i] == '/' && i + 1 < n && chars[i + 1] == '*' {
                    state.block_comment_depth += 1;
                    i += 2;
                    continue;
                }
                if chars[i] == '*' && i + 1 < n && chars[i + 1] == '/' {
                    i += 2;
                    state.block_comment_depth -= 1;
                    if state.block_comment_depth == 0 {
                        break;
                    }
                    continue;
                }
                i += 1;
            }
            push_token(&mut tokens, TokenKind::Comment, &chars[start..i]);
            continue;
        }

        if let Some(ml) = state.multiline_str {
            let start = i;
            while i < n {
                match ml {
                    MultiLineStr::TripleDouble => {
                        if chars[i] == '\\' && i + 1 < n {
                            i += 2;
                            continue;
                        }
                        if i + 2 < n && chars[i] == '"' && chars[i + 1] == '"' && chars[i + 2] == '"' {
                            i += 3;
                            state.multiline_str = None;
                            break;
                        }
                    }
                    MultiLineStr::TripleSingle => {
                        if chars[i] == '\\' && i + 1 < n {
                            i += 2;
                            continue;
                        }
                        if i + 2 < n && chars[i] == '\'' && chars[i + 1] == '\'' && chars[i + 2] == '\'' {
                            i += 3;
                            state.multiline_str = None;
                            break;
                        }
                    }
                    MultiLineStr::Backtick => {
                        if chars[i] == '\\' && i + 1 < n {
                            i += 2;
                            continue;
                        }
                        if chars[i] == '`' {
                            i += 1;
                            state.multiline_str = None;
                            break;
                        }
                    }
                    MultiLineStr::RustRaw(hashes) => {
                        if let Some(end_idx) = match_raw_closing(&chars, i, hashes) {
                            i = end_idx;
                            state.multiline_str = None;
                            break;
                        }
                    }
                }
                i += 1;
            }
            push_token(&mut tokens, TokenKind::String, &chars[start..i]);
            continue;
        }

        let ch = chars[i];

        // Whitespace
        if ch.is_whitespace() {
            let start = i;
            while i < n && chars[i].is_whitespace() {
                i += 1;
            }
            push_token(&mut tokens, TokenKind::Plain, &chars[start..i]);
            continue;
        }

        // Line comments
        if matches!(lang, Lang::Rust | Lang::TsJs | Lang::Wgsl | Lang::Generic)
            && ch == '/'
            && i + 1 < n
            && chars[i + 1] == '/'
        {
            push_token(&mut tokens, TokenKind::Comment, &chars[i..n]);
            break;
        }
        if matches!(lang, Lang::Python | Lang::Bash | Lang::Generic) && ch == '#' {
            push_token(&mut tokens, TokenKind::Comment, &chars[i..n]);
            break;
        }

        // Block comments (supporting nested `/* /* */ */` in Rust/WGSL)
        if matches!(lang, Lang::Rust | Lang::TsJs | Lang::Wgsl | Lang::Generic)
            && ch == '/'
            && i + 1 < n
            && chars[i + 1] == '*'
        {
            let start = i;
            i += 2;
            state.block_comment_depth = 1;
            while i < n {
                if nested_comments && chars[i] == '/' && i + 1 < n && chars[i + 1] == '*' {
                    state.block_comment_depth += 1;
                    i += 2;
                    continue;
                }
                if chars[i] == '*' && i + 1 < n && chars[i + 1] == '/' {
                    i += 2;
                    state.block_comment_depth -= 1;
                    if state.block_comment_depth == 0 {
                        break;
                    }
                    continue;
                }
                i += 1;
            }
            push_token(&mut tokens, TokenKind::Comment, &chars[start..i]);
            continue;
        }

        // Rust raw string literals `r"..."`, `r#"..."#`, `br#"..."#`
        if lang == Lang::Rust && (ch == 'r' || (ch == 'b' && i + 1 < n && chars[i + 1] == 'r')) {
            let start = i;
            let mut j = if ch == 'b' { i + 2 } else { i + 1 };
            let mut hashes = 0usize;
            while j < n && chars[j] == '#' {
                hashes += 1;
                j += 1;
            }
            if j < n && chars[j] == '"' {
                i = j + 1;
                let mut closed = false;
                while i < n {
                    if let Some(end_idx) = match_raw_closing(&chars, i, hashes) {
                        i = end_idx;
                        closed = true;
                        break;
                    }
                    i += 1;
                }
                if !closed {
                    state.multiline_str = Some(MultiLineStr::RustRaw(hashes));
                }
                push_token(&mut tokens, TokenKind::String, &chars[start..i]);
                continue;
            }
        }

        // Python triple-quoted multi-line strings (`"""` / `'''`)
        if lang == Lang::Python
            && i + 2 < n
            && ((ch == '"' && chars[i + 1] == '"' && chars[i + 2] == '"')
                || (ch == '\'' && chars[i + 1] == '\'' && chars[i + 2] == '\''))
        {
            let start = i;
            let ml = if ch == '"' {
                MultiLineStr::TripleDouble
            } else {
                MultiLineStr::TripleSingle
            };
            let q = ch;
            i += 3;
            let mut closed = false;
            while i < n {
                if chars[i] == '\\' && i + 1 < n {
                    i += 2;
                    continue;
                }
                if i + 2 < n && chars[i] == q && chars[i + 1] == q && chars[i + 2] == q {
                    i += 3;
                    closed = true;
                    break;
                }
                i += 1;
            }
            if !closed {
                state.multiline_str = Some(ml);
            }
            push_token(&mut tokens, TokenKind::String, &chars[start..i]);
            continue;
        }

        // Rust attributes `#[...]` / `#![...]`
        if lang == Lang::Rust
            && ch == '#'
            && ((i + 1 < n && chars[i + 1] == '[')
                || (i + 2 < n && chars[i + 1] == '!' && chars[i + 2] == '['))
        {
            let start = i;
            let mut depth = 0i32;
            while i < n {
                if chars[i] == '[' {
                    depth += 1;
                } else if chars[i] == ']' {
                    depth -= 1;
                    i += 1;
                    if depth <= 0 {
                        break;
                    }
                    continue;
                }
                i += 1;
            }
            push_token(&mut tokens, TokenKind::Macro, &chars[start..i]);
            continue;
        }

        // WGSL / Python / TS decorators `@attr`
        if matches!(lang, Lang::Wgsl | Lang::Python | Lang::TsJs)
            && ch == '@'
            && i + 1 < n
            && is_ident_start(chars[i + 1])
        {
            let start = i;
            i += 1;
            while i < n && is_ident_cont(chars[i]) {
                i += 1;
            }
            push_token(&mut tokens, TokenKind::Macro, &chars[start..i]);
            continue;
        }

        // Bash `$VAR` or `${VAR}`
        if lang == Lang::Bash && ch == '$' {
            let start = i;
            i += 1;
            if i < n && chars[i] == '{' {
                while i < n && chars[i] != '}' {
                    i += 1;
                }
                if i < n {
                    i += 1;
                }
            } else {
                while i < n && is_ident_cont(chars[i]) {
                    i += 1;
                }
            }
            push_token(&mut tokens, TokenKind::Macro, &chars[start..i]);
            continue;
        }

        // String literals (double, single, multi-line backtick)
        if ch == '"' || ch == '`' || (ch == '\'' && !is_rust_lifetime(&chars, i, lang)) {
            let quote = ch;
            let start = i;
            i += 1;
            let mut closed = false;
            while i < n {
                if chars[i] == '\\' && i + 1 < n {
                    i += 2;
                    continue;
                }
                if chars[i] == quote {
                    i += 1;
                    closed = true;
                    break;
                }
                i += 1;
            }
            if quote == '`' && !closed {
                state.multiline_str = Some(MultiLineStr::Backtick);
            }
            // In JSON, quoted keys followed by `:` are colored as Type for visual hierarchy.
            let kind = if lang == Lang::Json {
                let mut k = i;
                while k < n && chars[k].is_whitespace() {
                    k += 1;
                }
                if k < n && chars[k] == ':' {
                    TokenKind::Type
                } else {
                    TokenKind::String
                }
            } else {
                TokenKind::String
            };
            push_token(&mut tokens, kind, &chars[start..i]);
            continue;
        }

        // Rust lifetimes `'a`, `'static`
        if lang == Lang::Rust && ch == '\'' && is_rust_lifetime(&chars, i, lang) {
            let start = i;
            i += 1;
            while i < n && is_ident_cont(chars[i]) {
                i += 1;
            }
            push_token(&mut tokens, TokenKind::Type, &chars[start..i]);
            continue;
        }

        // Numbers (does not swallow `0..10`, `1.0.max()`, `42.to_string()`, or `0x1e-1`)
        if ch.is_ascii_digit()
            || (ch == '.' && i + 1 < n && chars[i + 1].is_ascii_digit())
            || (lang == Lang::Json && ch == '-' && i + 1 < n && chars[i + 1].is_ascii_digit())
        {
            let start = i;
            if chars[i] == '-' {
                i += 1;
            }
            if i + 1 < n
                && chars[i] == '0'
                && matches!(chars[i + 1], 'x' | 'X' | 'b' | 'B' | 'o' | 'O')
            {
                let radix = chars[i + 1].to_ascii_lowercase();
                i += 2;
                while i < n {
                    let c = chars[i];
                    let ok = match radix {
                        'x' => c.is_ascii_hexdigit() || c == '_',
                        'b' => c == '0' || c == '1' || c == '_',
                        'o' => ('0'..='7').contains(&c) || c == '_',
                        _ => false,
                    };
                    if ok {
                        i += 1;
                    } else {
                        break;
                    }
                }
                // Optional integer suffix like `u32`, `usize`, `i64`
                if i < n && matches!(chars[i], 'u' | 'i') {
                    while i < n && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                        i += 1;
                    }
                }
            } else {
                while i < n && (chars[i].is_ascii_digit() || chars[i] == '_') {
                    i += 1;
                }
                // Consume fractional decimal point ONLY when followed by a digit (never `..` or `.method()`).
                if i + 1 < n && chars[i] == '.' && chars[i + 1].is_ascii_digit() {
                    i += 1;
                    while i < n && (chars[i].is_ascii_digit() || chars[i] == '_') {
                        i += 1;
                    }
                }
                // Optional scientific exponent `e`/`E` followed by optional sign and digits.
                if i < n && (chars[i] == 'e' || chars[i] == 'E') {
                    let exp_start = i;
                    let mut j = i + 1;
                    if j < n && (chars[j] == '+' || chars[j] == '-') {
                        j += 1;
                    }
                    let mut has_exp_digits = false;
                    while j < n && (chars[j].is_ascii_digit() || chars[j] == '_') {
                        has_exp_digits = true;
                        j += 1;
                    }
                    if has_exp_digits {
                        i = j;
                    } else {
                        i = exp_start;
                    }
                }
                // Optional numeric type suffix (`f32`, `u64`, `usize`, etc.)
                if i < n && chars[i].is_ascii_alphabetic() {
                    while i < n && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                        i += 1;
                    }
                }
            }
            push_token(&mut tokens, TokenKind::Number, &chars[start..i]);
            continue;
        }

        // Identifiers, keywords, types, macros, and function calls
        if is_ident_start(ch) {
            let start = i;
            i += 1;
            while i < n && is_ident_cont(chars[i]) {
                i += 1;
            }
            let ident: String = chars[start..i].iter().collect();

            if lang == Lang::Rust && i < n && chars[i] == '!' {
                i += 1;
                push_token(&mut tokens, TokenKind::Macro, &chars[start..i]);
                continue;
            }

            let mut look = i;
            while look < n && chars[look].is_whitespace() {
                look += 1;
            }
            let followed_by_paren = look < n && chars[look] == '(';

            let kind = classify_identifier(&ident, lang, followed_by_paren);
            tokens.push(Token { kind, text: ident });
            continue;
        }

        // Operators and punctuation
        if is_operator_char(ch) {
            let start = i;
            i += 1;
            while i < n && is_operator_char(chars[i]) {
                i += 1;
            }
            push_token(&mut tokens, TokenKind::Operator, &chars[start..i]);
            continue;
        }

        // Fallback single character
        push_token(&mut tokens, TokenKind::Plain, &chars[i..i + 1]);
        i += 1;
    }

    tokens
}

fn push_token(out: &mut Vec<Token>, kind: TokenKind, chars: &[char]) {
    let text: String = chars.iter().collect();
    if !text.is_empty() {
        out.push(Token { kind, text });
    }
}

fn is_ident_start(c: char) -> bool {
    c.is_ascii_alphabetic() || c == '_'
}

fn is_ident_cont(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

fn is_operator_char(c: char) -> bool {
    matches!(
        c,
        '+' | '-' | '*' | '/' | '%' | '=' | '!' | '<' | '>' | '&' | '|' | '^' | '~' | ':' | ';' | ',' | '.' | '?' | '(' | ')' | '[' | ']' | '{' | '}'
    )
}

fn is_rust_lifetime(chars: &[char], idx: usize, lang: Lang) -> bool {
    if lang != Lang::Rust || idx + 1 >= chars.len() || !is_ident_start(chars[idx + 1]) {
        return false;
    }
    let mut k = idx + 1;
    while k < chars.len() && is_ident_cont(chars[k]) {
        k += 1;
    }
    // If closed by a quote `'a'`, it is a char literal, not a lifetime.
    !(k < chars.len() && chars[k] == '\'')
}

fn classify_identifier(ident: &str, lang: Lang, followed_by_paren: bool) -> TokenKind {
    let is_kw = match lang {
        Lang::Rust => matches!(
            ident,
            "as" | "async"
                | "await"
                | "break"
                | "const"
                | "continue"
                | "crate"
                | "dyn"
                | "else"
                | "enum"
                | "extern"
                | "false"
                | "fn"
                | "for"
                | "if"
                | "impl"
                | "in"
                | "let"
                | "loop"
                | "match"
                | "mod"
                | "move"
                | "mut"
                | "pub"
                | "ref"
                | "return"
                | "self"
                | "Self"
                | "static"
                | "struct"
                | "super"
                | "trait"
                | "true"
                | "type"
                | "unsafe"
                | "use"
                | "where"
                | "while"
        ),
        Lang::TsJs => matches!(
            ident,
            "as" | "async"
                | "await"
                | "break"
                | "case"
                | "catch"
                | "class"
                | "const"
                | "continue"
                | "default"
                | "delete"
                | "do"
                | "else"
                | "enum"
                | "export"
                | "extends"
                | "false"
                | "finally"
                | "for"
                | "from"
                | "function"
                | "if"
                | "implements"
                | "import"
                | "in"
                | "instanceof"
                | "interface"
                | "keyof"
                | "let"
                | "new"
                | "null"
                | "of"
                | "return"
                | "switch"
                | "this"
                | "throw"
                | "true"
                | "try"
                | "type"
                | "typeof"
                | "undefined"
                | "var"
                | "void"
                | "while"
        ),
        Lang::Python => matches!(
            ident,
            "and"
                | "as"
                | "assert"
                | "async"
                | "await"
                | "break"
                | "class"
                | "continue"
                | "def"
                | "del"
                | "elif"
                | "else"
                | "except"
                | "False"
                | "finally"
                | "for"
                | "from"
                | "global"
                | "if"
                | "import"
                | "in"
                | "is"
                | "lambda"
                | "None"
                | "nonlocal"
                | "not"
                | "or"
                | "pass"
                | "raise"
                | "return"
                | "self"
                | "True"
                | "try"
                | "while"
                | "with"
                | "yield"
        ),
        Lang::Wgsl => matches!(
            ident,
            "alias"
                | "break"
                | "case"
                | "const"
                | "continue"
                | "default"
                | "discard"
                | "else"
                | "enable"
                | "false"
                | "fn"
                | "for"
                | "if"
                | "let"
                | "loop"
                | "override"
                | "return"
                | "struct"
                | "switch"
                | "true"
                | "var"
                | "while"
        ),
        Lang::Json => matches!(ident, "true" | "false" | "null"),
        Lang::Bash => matches!(
            ident,
            "case"
                | "do"
                | "done"
                | "elif"
                | "else"
                | "esac"
                | "exit"
                | "export"
                | "false"
                | "fi"
                | "for"
                | "function"
                | "if"
                | "in"
                | "local"
                | "readonly"
                | "return"
                | "set"
                | "then"
                | "true"
                | "unset"
                | "while"
        ),
        Lang::Generic => matches!(
            ident,
            "if" | "else"
                | "for"
                | "while"
                | "return"
                | "fn"
                | "function"
                | "def"
                | "let"
                | "const"
                | "var"
                | "struct"
                | "class"
                | "true"
                | "false"
                | "null"
        ),
    };
    if is_kw {
        return TokenKind::Keyword;
    }

    let is_builtin_type = match lang {
        Lang::Rust => matches!(
            ident,
            "bool" | "char" | "str" | "u8" | "u16" | "u32" | "u64" | "u128" | "usize" | "i8"
                | "i16" | "i32" | "i64" | "i128" | "isize" | "f32" | "f64" | "String" | "Vec"
                | "Option" | "Result" | "Box" | "Arc" | "Rc" | "HashMap" | "HashSet" | "Path"
                | "PathBuf"
        ),
        Lang::TsJs => matches!(
            ident,
            "number" | "string" | "boolean" | "any" | "unknown" | "never" | "object" | "bigint"
                | "symbol" | "Promise" | "Array" | "Record" | "Map" | "Set"
        ),
        Lang::Python => matches!(
            ident,
            "int" | "float" | "str" | "bool" | "list" | "dict" | "tuple" | "set" | "bytes"
                | "Optional" | "List" | "Dict" | "Any"
        ),
        Lang::Wgsl => matches!(
            ident,
            "u32" | "i32" | "f32" | "f16" | "bool" | "vec2" | "vec3" | "vec4" | "mat2x2"
                | "mat3x3" | "mat4x4" | "array" | "texture_2d" | "texture_storage_2d" | "sampler"
                | "uniform" | "storage" | "read" | "write" | "read_write"
        ),
        _ => false,
    };
    if is_builtin_type {
        return TokenKind::Type;
    }

    if followed_by_paren {
        return TokenKind::Function;
    }

    if ident
        .chars()
        .next()
        .map(|c| c.is_ascii_uppercase())
        .unwrap_or(false)
        && ident.chars().any(|c| c.is_ascii_lowercase())
    {
        return TokenKind::Type;
    }

    TokenKind::Plain
}

/// Loaded primary monospace font and lazily-loaded CJK fallback fonts.
pub struct MonospaceFontSet {
    primary_bytes: Vec<u8>,
    fallback_bytes: std::sync::OnceLock<Vec<Vec<u8>>>,
}

impl MonospaceFontSet {
    /// Load primary monospace font (`font_path` override or platform default); CJK fallbacks load lazily on demand.
    pub fn load(font_path: Option<&Path>) -> Result<Self, String> {
        let primary_bytes = if let Some(path) = font_path {
            let bytes = fs::read(path).map_err(|e| {
                format!(
                    "Failed to read custom code_card font '{}': {}",
                    path.display(),
                    e
                )
            })?;
            FontRef::try_from_slice_and_index(&bytes, 0).map_err(|e| {
                format!(
                    "Failed to parse custom code_card font '{}': {}",
                    path.display(),
                    e
                )
            })?;
            bytes
        } else {
            load_platform_monospace_font()?
        };

        Ok(Self {
            primary_bytes,
            fallback_bytes: std::sync::OnceLock::new(),
        })
    }

    fn primary(&self) -> FontRef<'_> {
        FontRef::try_from_slice_and_index(&self.primary_bytes, 0).expect("validated font")
    }

    fn fallbacks(&self, needs_non_ascii: bool) -> Vec<FontRef<'_>> {
        if !needs_non_ascii {
            return Vec::new();
        }
        let loaded = self.fallback_bytes.get_or_init(|| {
            let mut out = Vec::new();
            for candidate in cjk_fallback_candidates() {
                if let Ok(bytes) = fs::read(candidate) {
                    if FontRef::try_from_slice_and_index(&bytes, 0).is_ok() {
                        out.push(bytes);
                    }
                }
            }
            out
        });
        loaded
            .iter()
            .filter_map(|b| FontRef::try_from_slice_and_index(b, 0).ok())
            .collect()
    }
}

fn load_platform_monospace_font() -> Result<Vec<u8>, String> {
    let candidates: &[&str] = &[
        // Windows
        r"C:\Windows\Fonts\consolab.ttf",
        r"C:\Windows\Fonts\consola.ttf",
        r"C:\Windows\Fonts\lucon.ttf",
        // macOS
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/SFNSMono.ttf",
        "/Library/Fonts/SFMono-Regular.otf",
        "/System/Library/Fonts/Monaco.ttf",
        // Linux
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansMono-Regular.ttf",
        "/usr/share/fonts/truetype/ubuntu/UbuntuMono-R.ttf",
        "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
    ];

    for path in candidates {
        if let Ok(bytes) = fs::read(path) {
            if FontRef::try_from_slice_and_index(&bytes, 0).is_ok() {
                return Ok(bytes);
            }
        }
    }

    Err("No system monospace font found; please specify code_card font_path".into())
}

fn cjk_fallback_candidates() -> &'static [&'static str] {
    &[
        // Windows
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\mingliu.ttc",
        r"C:\Windows\Fonts\simsun.ttc",
        r"C:\Windows\Fonts\meiryo.ttc",
        r"C:\Windows\Fonts\malgun.ttf",
        // macOS
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        // Linux
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    ]
}

/// Shared layout metrics computed once per code card for both direct and pre-rendered paths.
struct CodeCardLayout {
    theme: CodeTheme,
    font_size: f32,
    scale: PxScale,
    cell_w: f32,
    line_h: f32,
    ascent: f32,
    radius: f32,
    pad: f32,
    title_bar_h: f32,
    digits: usize,
    code_x0: f32,
    has_focus: bool,
    dim_alpha: f32,
}

impl CodeCardLayout {
    fn compute(
        spec: &CodeCardSpec<'_>,
        width: u32,
        height: u32,
        primary: &FontRef<'_>,
        total_lines: u32,
    ) -> Self {
        let theme = CodeTheme::from_name(spec.theme);
        let font_size = spec.font_size.max(8.0);
        let scale = PxScale::from(font_size);
        let scaled_primary = primary.as_scaled(scale);
        let cell_w = scaled_primary
            .h_advance(primary.glyph_id('M'))
            .max(font_size * 0.55);
        let line_h = (font_size * 1.45).round().max(12.0);
        let ascent = scaled_primary.ascent();

        let radius = spec
            .border_radius
            .max(0.0)
            .min((width.min(height) as f32) * 0.5);
        let pad = spec.padding.max(8.0);
        let title_bar_h = if spec.title.is_some() {
            (font_size * 1.9).round().max(34.0)
        } else {
            0.0
        };

        let max_line_num = spec.start_line.saturating_add(total_lines.saturating_sub(1));
        let digits = max_line_num.to_string().len().max(2);
        let gutter_w = if spec.line_numbers {
            digits as f32 * cell_w + pad * 0.85
        } else {
            0.0
        };
        let code_x0 = pad + gutter_w;
        let has_focus = !spec.focus_lines.is_empty();
        let dim_alpha = spec.dim_opacity.clamp(0.0, 1.0);

        Self {
            theme,
            font_size,
            scale,
            cell_w,
            line_h,
            ascent,
            radius,
            pad,
            title_bar_h,
            digits,
            code_x0,
            has_focus,
            dim_alpha,
        }
    }
}

fn draw_card_header(
    canvas: &mut RgbaBuffer,
    spec: &CodeCardSpec<'_>,
    layout: &CodeCardLayout,
    primary: &FontRef<'_>,
    fallbacks: &[FontRef<'_>],
) {
    draw_window_chrome(canvas, &layout.theme, layout.radius, layout.title_bar_h);

    if let Some(title) = spec.title {
        let cy = layout.title_bar_h * 0.5;
        let dot_r = (layout.title_bar_h * 0.16).clamp(4.0, 8.0);
        let dot_x0 = layout.pad.max(18.0) + dot_r;
        let dot_gap = dot_r * 3.1;
        draw_aa_circle(canvas, dot_x0, cy, dot_r, [255, 95, 86], layout.radius);
        draw_aa_circle(
            canvas,
            dot_x0 + dot_gap,
            cy,
            dot_r,
            [255, 189, 46],
            layout.radius,
        );
        draw_aa_circle(
            canvas,
            dot_x0 + dot_gap * 2.0,
            cy,
            dot_r,
            [39, 201, 63],
            layout.radius,
        );

        let title_scale = PxScale::from((layout.font_size * 0.85).max(11.0));
        let title_w =
            measure_text_mono(title, primary, fallbacks, title_scale, layout.cell_w * 0.85);
        let title_x =
            ((canvas.width as f32 - title_w) * 0.5).max(dot_x0 + dot_gap * 2.0 + dot_r + 12.0);
        let title_baseline = cy + primary.as_scaled(title_scale).ascent() * 0.36;
        draw_text_run(
            canvas,
            title,
            title_x,
            title_baseline,
            title_scale,
            layout.cell_w * 0.85,
            layout.theme.title_fg,
            1.0,
            primary,
            fallbacks,
            0.0,
            layout.title_bar_h,
            canvas.width as f32,
            layout.radius,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_code_line_row(
    canvas: &mut RgbaBuffer,
    spec: &CodeCardSpec<'_>,
    layout: &CodeCardLayout,
    line_num: u32,
    line_tokens: &[Token],
    row_y: f32,
    clip_y0: f32,
    clip_y1: f32,
    focus_clip_y1: f32,
    card_radius: f32,
    primary: &FontRef<'_>,
    fallbacks: &[FontRef<'_>],
) {
    let width = canvas.width as f32;
    let focused = !layout.has_focus || spec.focus_lines.iter().any(|r| r.contains(line_num));
    let line_opacity = if focused { 1.0 } else { layout.dim_alpha };

    if layout.has_focus && focused {
        draw_clipped_rect(
            canvas,
            0.0,
            row_y,
            width,
            row_y + layout.line_h,
            layout.theme.focus_bg,
            clip_y0,
            focus_clip_y1,
            card_radius,
        );
        draw_clipped_rect(
            canvas,
            0.0,
            row_y,
            4.0,
            row_y + layout.line_h,
            [
                layout.theme.focus_accent[0],
                layout.theme.focus_accent[1],
                layout.theme.focus_accent[2],
                255,
            ],
            clip_y0,
            focus_clip_y1,
            card_radius,
        );
    }

    let baseline_y = row_y + (layout.line_h - layout.font_size) * 0.5 + layout.ascent * 0.88;

    if spec.line_numbers {
        let num_str = format!("{:>width$}", line_num, width = layout.digits);
        draw_text_run(
            canvas,
            &num_str,
            layout.pad,
            baseline_y,
            layout.scale,
            layout.cell_w,
            layout.theme.line_num_fg,
            line_opacity,
            primary,
            fallbacks,
            clip_y0,
            clip_y1,
            width,
            card_radius,
        );
    }

    let mut cursor_x = layout.code_x0;
    for tok in line_tokens {
        let color = layout.theme.token_color(tok.kind);
        cursor_x = draw_text_run(
            canvas,
            &tok.text,
            cursor_x,
            baseline_y,
            layout.scale,
            layout.cell_w,
            color,
            line_opacity,
            primary,
            fallbacks,
            clip_y0,
            clip_y1,
            width - layout.pad,
            card_radius,
        );
    }

    let line_badges: Vec<&CodeBadge> = spec.badges.iter().filter(|b| b.line == line_num).collect();
    if !line_badges.is_empty() {
        let badge_scale = PxScale::from((layout.font_size * 0.72).max(10.0));
        let badge_cell_w = layout.cell_w * 0.72;
        let pill_h = (layout.line_h * 0.78).max(16.0);
        let pill_y0 = row_y + (layout.line_h - pill_h) * 0.5;
        let pill_r = pill_h * 0.5;
        let pill_pad_x = (layout.font_size * 0.55).max(8.0);
        const BADGE_GAP: f32 = 8.0;

        let pill_widths: Vec<f32> = line_badges
            .iter()
            .map(|b| {
                measure_text_mono(&b.text, primary, fallbacks, badge_scale, badge_cell_w)
                    + pill_pad_x * 2.0
            })
            .collect();
        let total_badges_w: f32 = pill_widths.iter().sum::<f32>()
            + BADGE_GAP * (pill_widths.len().saturating_sub(1) as f32);
        let right_limit = width - layout.pad;
        let mut next_x = (cursor_x + 18.0).max(layout.code_x0 + 18.0);
        if next_x + total_badges_w > right_limit {
            next_x = (right_limit - total_badges_w).max(layout.code_x0);
        }

        for (badge, pill_w) in line_badges.iter().zip(pill_widths.iter().copied()) {
            let bg_rgb = badge.color.unwrap_or(layout.theme.default_badge_bg);
            draw_aa_rounded_pill(
                canvas,
                next_x,
                pill_y0,
                pill_w,
                pill_h,
                pill_r,
                [bg_rgb[0], bg_rgb[1], bg_rgb[2], 240],
                clip_y0,
                clip_y1,
                card_radius,
            );

            let lum =
                0.2126 * bg_rgb[0] as f32 + 0.7152 * bg_rgb[1] as f32 + 0.0722 * bg_rgb[2] as f32;
            let fg_rgb = if lum > 140.0 {
                [18, 20, 28]
            } else {
                [248, 250, 252]
            };

            let badge_ascent = primary.as_scaled(badge_scale).ascent();
            let badge_baseline = pill_y0 + pill_h * 0.5 + badge_ascent * 0.36;
            draw_text_run(
                canvas,
                &badge.text,
                next_x + pill_pad_x,
                badge_baseline,
                badge_scale,
                badge_cell_w,
                fg_rgb,
                1.0,
                primary,
                fallbacks,
                clip_y0,
                clip_y1,
                width - layout.pad * 0.5,
                card_radius,
            );

            next_x += pill_w + 8.0;
        }
    }
}

/// Pre-rasterized static code card window + full unclipped code strip for
/// sub-millisecond scrolling without re-tokenizing or re-rasterizing glyphs per frame.
pub struct PreRenderedCodeCard {
    chrome: RgbaBuffer,
    content_strip: RgbaBuffer,
    title_bar_y: u32,
    content_bottom_y: u32,
    radius: f32,
    border_rgb: [u8; 3],
}

impl PreRenderedCodeCard {
    /// Pre-render the static window chrome and full code strip once for `width x height`.
    /// Returns `None` if the full code strip would exceed the 16384 px height safety cap.
    pub fn build(
        spec: &CodeCardSpec<'_>,
        width: u32,
        height: u32,
        fonts: &MonospaceFontSet,
    ) -> Result<Option<Self>, String> {
        if width == 0 || height == 0 {
            return Ok(None);
        }

        let primary = fonts.primary();
        let needs_non_ascii = !spec.code.is_ascii()
            || spec.title.map(|t| !t.is_ascii()).unwrap_or(false)
            || spec.badges.iter().any(|b| !b.text.is_ascii());
        let fallbacks = fonts.fallbacks(needs_non_ascii);

        let tokenized_lines = tokenize_lines(spec.code, spec.language);
        let total_lines = tokenized_lines.len() as u32;
        let layout = CodeCardLayout::compute(spec, width, height, &primary, total_lines);

        let strip_h_f = layout.pad + (total_lines as f32) * layout.line_h + layout.pad;
        let strip_h = strip_h_f.ceil().max(1.0) as u32;
        if strip_h > 16_384 || (width as u64) * (strip_h as u64) * 4 > 64 * 1024 * 1024 {
            return Ok(None);
        }

        // 1. Render static chrome (rounded background + border + title bar + dots + title)
        let mut chrome = RgbaBuffer::new(width, height);
        draw_card_header(&mut chrome, spec, &layout, &primary, &fallbacks);

        // 2. Render full unclipped code strip once on solid theme.bg
        let mut content_strip = RgbaBuffer::new(width, strip_h);
        for px in content_strip.data.as_chunks_mut::<4>().0 {
            px[0] = layout.theme.bg[0];
            px[1] = layout.theme.bg[1];
            px[2] = layout.theme.bg[2];
            px[3] = 255;
        }

        for (idx, line_tokens) in tokenized_lines.iter().enumerate() {
            let line_num = spec.start_line + idx as u32;
            let row_y = layout.pad + (idx as f32) * layout.line_h;
            draw_code_line_row(
                &mut content_strip,
                spec,
                &layout,
                line_num,
                line_tokens,
                row_y,
                0.0,
                strip_h as f32,
                strip_h as f32,
                0.0,
                &primary,
                &fallbacks,
            );
        }

        let title_bar_y = (layout.title_bar_h.ceil() as u32).min(height);
        let content_bottom_y = ((height as f32 - layout.pad * 0.5)
            .floor()
            .max(title_bar_y as f32) as u32)
            .min(height);

        Ok(Some(Self {
            chrome,
            content_strip,
            title_bar_y,
            content_bottom_y,
            radius: layout.radius,
            border_rgb: layout.theme.border,
        }))
    }

    /// Composite the scrolled viewport into a card buffer via fast row-wise memcpy (~0.15 ms)
    /// while preserving the 1 px anti-aliased rounded border on corner rows.
    pub fn compose_at_scroll(&self, scroll_y: f32) -> RgbaBuffer {
        let mut out = self.chrome.clone();
        let w = out.width as usize;
        let h = out.height as usize;
        if w <= 2 || h == 0 {
            return out;
        }
        let strip_h = self.content_strip.height as i32;
        let scroll_px = scroll_y.round() as i32;
        let r_ceil = (self.radius.ceil() as usize).min(h / 2).min(w / 2);
        let safe_bottom = h.saturating_sub(r_ceil + 2);
        let y_start = (self.title_bar_y as usize).max(1);
        let y_end = (self.content_bottom_y as usize).min(h.saturating_sub(1));
        let row_bytes = w * 4;
        let wf = w as f32;
        let hf = h as f32;

        for y in y_start..y_end {
            let sy = (y as i32 - self.title_bar_y as i32) + scroll_px;
            if sy < 0 || sy >= strip_h {
                continue;
            }
            let src_row = (sy as usize) * row_bytes;
            let dst_row = y * row_bytes;
            if y < safe_bottom && y >= r_ceil + 2 {
                // Fast interior row copy preserving 1 px left/right border
                out.data[dst_row + 4..dst_row + row_bytes - 4]
                    .copy_from_slice(&self.content_strip.data[src_row + 4..src_row + row_bytes - 4]);
            } else {
                // Corner row: preserve chrome's precomputed rounded alpha and blend the 1 px border arc
                let py = y as f32 + 0.5;
                for x in 1..(w - 1) {
                    let di = dst_row + x * 4;
                    let ca = out.data[di + 3];
                    if ca == 0 {
                        continue;
                    }
                    let si = src_row + x * 4;
                    let sr = self.content_strip.data[si] as f32;
                    let sg = self.content_strip.data[si + 1] as f32;
                    let sb = self.content_strip.data[si + 2] as f32;
                    if self.radius > 0.0 {
                        let px = x as f32 + 0.5;
                        let sdf = rounded_rect_sdf(px, py, 0.0, 0.0, wf, hf, self.radius);
                        if sdf > -1.25 {
                            let bt = ((sdf + 1.25) / 1.25).clamp(0.0, 0.65);
                            out.data[di] =
                                (sr * (1.0 - bt) + self.border_rgb[0] as f32 * bt).round() as u8;
                            out.data[di + 1] =
                                (sg * (1.0 - bt) + self.border_rgb[1] as f32 * bt).round() as u8;
                            out.data[di + 2] =
                                (sb * (1.0 - bt) + self.border_rgb[2] as f32 * bt).round() as u8;
                            continue;
                        }
                    }
                    out.data[di] = self.content_strip.data[si];
                    out.data[di + 1] = self.content_strip.data[si + 1];
                    out.data[di + 2] = self.content_strip.data[si + 2];
                }
            }
        }
        out
    }
}

/// Render a syntax-highlighted monospace code card into a straight RGBA buffer.
pub fn render_code_card(
    spec: &CodeCardSpec<'_>,
    width: u32,
    height: u32,
) -> Result<RgbaBuffer, String> {
    if width == 0 || height == 0 {
        return Ok(RgbaBuffer::new(width, height));
    }

    let fonts = MonospaceFontSet::load(spec.font_path)?;
    render_code_card_with_fonts(spec, width, height, &fonts)
}

/// Render a code card using a pre-loaded `MonospaceFontSet`.
pub fn render_code_card_with_fonts(
    spec: &CodeCardSpec<'_>,
    width: u32,
    height: u32,
    fonts: &MonospaceFontSet,
) -> Result<RgbaBuffer, String> {
    let mut canvas = RgbaBuffer::new(width, height);
    if width == 0 || height == 0 {
        return Ok(canvas);
    }

    let primary = fonts.primary();
    let needs_non_ascii = !spec.code.is_ascii()
        || spec.title.map(|t| !t.is_ascii()).unwrap_or(false)
        || spec.badges.iter().any(|b| !b.text.is_ascii());
    let fallbacks = fonts.fallbacks(needs_non_ascii);

    let tokenized_lines = tokenize_lines(spec.code, spec.language);
    let total_lines = tokenized_lines.len() as u32;
    let layout = CodeCardLayout::compute(spec, width, height, &primary, total_lines);

    draw_card_header(&mut canvas, spec, &layout, &primary, &fallbacks);

    let content_top = layout.title_bar_h + layout.pad;
    let content_bottom = (height as f32 - layout.pad * 0.5).max(content_top + 1.0);

    for (idx, line_tokens) in tokenized_lines.iter().enumerate() {
        let line_num = spec.start_line + idx as u32;
        let row_y = content_top + (idx as f32) * layout.line_h - spec.scroll_y;
        if row_y + layout.line_h < layout.title_bar_h || row_y > height as f32 {
            continue;
        }
        draw_code_line_row(
            &mut canvas,
            spec,
            &layout,
            line_num,
            line_tokens,
            row_y,
            layout.title_bar_h,
            content_bottom,
            height as f32,
            layout.radius,
            &primary,
            &fallbacks,
        );
    }

    Ok(canvas)
}

#[inline]
fn rounded_rect_sdf(px: f32, py: f32, x0: f32, y0: f32, x1: f32, y1: f32, r: f32) -> f32 {
    let cx = (x0 + x1) * 0.5;
    let cy = (y0 + y1) * 0.5;
    let hx = (x1 - x0) * 0.5 - r;
    let hy = (y1 - y0) * 0.5 - r;
    let dx = (px - cx).abs() - hx.max(0.0);
    let dy = (py - cy).abs() - hy.max(0.0);
    let out_dist = (dx.max(0.0).powi(2) + dy.max(0.0).powi(2)).sqrt();
    let in_dist = dx.max(dy).min(0.0);
    out_dist + in_dist - r
}

#[inline]
fn card_mask_alpha(px: f32, py: f32, width: u32, height: u32, radius: f32) -> f32 {
    if radius <= 0.0 {
        return 1.0;
    }
    let sdf = rounded_rect_sdf(px, py, 0.0, 0.0, width as f32, height as f32, radius);
    (0.5 - sdf).clamp(0.0, 1.0)
}

fn draw_window_chrome(canvas: &mut RgbaBuffer, theme: &CodeTheme, radius: f32, title_bar_h: f32) {
    let w = canvas.width;
    let h = canvas.height;
    for y in 0..h {
        let py = y as f32 + 0.5;
        let is_chrome = title_bar_h > 0.0 && py < title_bar_h;
        let base_rgb = if is_chrome { theme.chrome_bg } else { theme.bg };
        for x in 0..w {
            let px = x as f32 + 0.5;
            let sdf = if radius > 0.0 {
                rounded_rect_sdf(px, py, 0.0, 0.0, w as f32, h as f32, radius)
            } else {
                let d_edge = px
                    .min(w as f32 - px)
                    .min(py)
                    .min(h as f32 - py);
                -d_edge
            };
            let mask_a = (0.5 - sdf).clamp(0.0, 1.0);
            if mask_a <= 0.0 {
                continue;
            }
            let border_t = if sdf > -1.25 {
                ((sdf + 1.25) / 1.25).clamp(0.0, 0.65)
            } else {
                0.0
            };
            let r = (base_rgb[0] as f32 * (1.0 - border_t) + theme.border[0] as f32 * border_t)
                .round() as u8;
            let g = (base_rgb[1] as f32 * (1.0 - border_t) + theme.border[1] as f32 * border_t)
                .round() as u8;
            let b = (base_rgb[2] as f32 * (1.0 - border_t) + theme.border[2] as f32 * border_t)
                .round() as u8;
            let a = (mask_a * 255.0).round().clamp(0.0, 255.0) as u8;
            canvas.set_pixel(x, y, [r, g, b, a]);
        }
    }
}

fn draw_aa_circle(
    canvas: &mut RgbaBuffer,
    cx: f32,
    cy: f32,
    r: f32,
    rgb: [u8; 3],
    card_radius: f32,
) {
    let x0 = ((cx - r - 1.5).floor() as i32).max(0) as u32;
    let y0 = ((cy - r - 1.5).floor() as i32).max(0) as u32;
    let x1 = ((cx + r + 1.5).ceil() as i32).min(canvas.width as i32) as u32;
    let y1 = ((cy + r + 1.5).ceil() as i32).min(canvas.height as i32) as u32;

    for y in y0..y1 {
        let py = y as f32 + 0.5;
        for x in x0..x1 {
            let px = x as f32 + 0.5;
            let dist = ((px - cx).powi(2) + (py - cy).powi(2)).sqrt() - r;
            let cov = (0.5 - dist).clamp(0.0, 1.0)
                * card_mask_alpha(px, py, canvas.width, canvas.height, card_radius);
            if cov > 0.0 {
                let a = (cov * 255.0).round().clamp(0.0, 255.0) as u8;
                canvas.blend_over(x, y, [rgb[0], rgb[1], rgb[2], a]);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_clipped_rect(
    canvas: &mut RgbaBuffer,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    rgba: [u8; 4],
    clip_y0: f32,
    clip_y1: f32,
    card_radius: f32,
) {
    let ix0 = (x0.floor() as i32).max(0) as u32;
    let iy0 = (y0.max(clip_y0).floor() as i32).max(0) as u32;
    let ix1 = (x1.ceil() as i32).min(canvas.width as i32) as u32;
    let iy1 = (y1.min(clip_y1).ceil() as i32).min(canvas.height as i32) as u32;

    for y in iy0..iy1 {
        let py = y as f32 + 0.5;
        for x in ix0..ix1 {
            let px = x as f32 + 0.5;
            let mask = card_mask_alpha(px, py, canvas.width, canvas.height, card_radius);
            if mask > 0.0 {
                let a = ((rgba[3] as f32) * mask).round().clamp(0.0, 255.0) as u8;
                canvas.blend_over(x, y, [rgba[0], rgba[1], rgba[2], a]);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_aa_rounded_pill(
    canvas: &mut RgbaBuffer,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    r: f32,
    rgba: [u8; 4],
    clip_y0: f32,
    clip_y1: f32,
    card_radius: f32,
) {
    let ix0 = ((x - 1.0).floor() as i32).max(0) as u32;
    let iy0 = ((y.max(clip_y0) - 1.0).floor() as i32).max(0) as u32;
    let ix1 = ((x + w + 1.0).ceil() as i32).min(canvas.width as i32) as u32;
    let iy1 = ((y + h).min(clip_y1) + 1.0).ceil() as i32;
    let iy1 = iy1.min(canvas.height as i32).max(0) as u32;

    let eff_r = r.min(w * 0.5).min(h * 0.5);
    for py_i in iy0..iy1 {
        let py = py_i as f32 + 0.5;
        if py < clip_y0 || py > clip_y1 {
            continue;
        }
        for px_i in ix0..ix1 {
            let px = px_i as f32 + 0.5;
            let sdf = rounded_rect_sdf(px, py, x, y, x + w, y + h, eff_r);
            let cov = (0.5 - sdf).clamp(0.0, 1.0)
                * card_mask_alpha(px, py, canvas.width, canvas.height, card_radius);
            if cov > 0.0 {
                let a = ((rgba[3] as f32) * cov).round().clamp(0.0, 255.0) as u8;
                canvas.blend_over(px_i, py_i, [rgba[0], rgba[1], rgba[2], a]);
            }
        }
    }
}

fn is_wide_glyph(ch: char) -> bool {
    let cp = ch as u32;
    // Exclude half-width katakana and half-width forms (0xFF61..=0xFFDC, 0xFFE8..=0xFFEE).
    (0x3000..=0x30FF).contains(&cp)
        || (0x3400..=0x4DBF).contains(&cp)
        || (0x4E00..=0x9FFF).contains(&cp)
        || (0xAC00..=0xD7AF).contains(&cp)
        || (0xF900..=0xFAFF).contains(&cp)
        || (0xFF01..=0xFF60).contains(&cp)
        || (0xFFE0..=0xFFE6).contains(&cp)
        || (0x2600..=0x27BF).contains(&cp)
        || (0x1F300..=0x1FAFF).contains(&cp)
}

fn pick_font_for_char<'a>(
    ch: char,
    primary: &'a FontRef<'a>,
    fallbacks: &'a [FontRef<'a>],
) -> &'a FontRef<'a> {
    if primary.glyph_id(ch).0 != 0 {
        return primary;
    }
    for fb in fallbacks {
        if fb.glyph_id(ch).0 != 0 {
            return fb;
        }
    }
    primary
}

fn measure_text_mono(
    text: &str,
    primary: &FontRef<'_>,
    fallbacks: &[FontRef<'_>],
    scale: PxScale,
    cell_w: f32,
) -> f32 {
    let mut w = 0.0f32;
    for ch in text.chars() {
        if ch == '\t' {
            w += cell_w * 4.0;
        } else if is_wide_glyph(ch) {
            let font = pick_font_for_char(ch, primary, fallbacks);
            let adv = font.as_scaled(scale).h_advance(font.glyph_id(ch));
            w += adv.max(cell_w * 1.8);
        } else {
            w += cell_w;
        }
    }
    w
}

#[allow(clippy::too_many_arguments)]
fn draw_text_run(
    canvas: &mut RgbaBuffer,
    text: &str,
    start_x: f32,
    baseline_y: f32,
    scale: PxScale,
    cell_w: f32,
    rgb: [u8; 3],
    opacity: f32,
    primary: &FontRef<'_>,
    fallbacks: &[FontRef<'_>],
    clip_y0: f32,
    clip_y1: f32,
    clip_x1: f32,
    card_radius: f32,
) -> f32 {
    let mut cursor_x = start_x;
    for ch in text.chars() {
        if ch == '\t' {
            cursor_x += cell_w * 4.0;
            continue;
        }

        let font = pick_font_for_char(ch, primary, fallbacks);
        let gid = font.glyph_id(ch);
        let adv = if is_wide_glyph(ch) {
            font.as_scaled(scale).h_advance(gid).max(cell_w * 1.8)
        } else {
            cell_w
        };

        if !ch.is_whitespace() && cursor_x < clip_x1 {
            let glyph = gid.with_scale_and_position(scale, ab_glyph::point(cursor_x, baseline_y));
            if let Some(outlined) = font.outline_glyph(glyph) {
                let bounds = outlined.px_bounds();
                outlined.draw(|gx, gy, cov| {
                    let px = bounds.min.x.floor() as i32 + gx as i32;
                    let py = bounds.min.y.floor() as i32 + gy as i32;
                    if px < 0 || py < 0 {
                        return;
                    }
                    let u_x = px as u32;
                    let u_y = py as u32;
                    if u_x >= canvas.width || u_y >= canvas.height {
                        return;
                    }
                    let f_x = u_x as f32 + 0.5;
                    let f_y = u_y as f32 + 0.5;
                    if f_x > clip_x1 || f_y < clip_y0 || f_y > clip_y1 {
                        return;
                    }
                    let card_a = card_mask_alpha(f_x, f_y, canvas.width, canvas.height, card_radius);
                    let eff = (cov * opacity * card_a).clamp(0.0, 1.0);
                    if eff > 0.0 {
                        let a = (eff * 255.0).round().clamp(0.0, 255.0) as u8;
                        canvas.blend_over(u_x, u_y, [rgb[0], rgb[1], rgb[2], a]);
                    }
                });
            }
        }

        cursor_x += adv;
    }
    cursor_x
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rust_tokenizer_highlights_keywords_macros_strings_comments() {
        let code = "// comment\n#[derive(Debug)]\nfn main() -> u32 {\n    println!(\"hi\");\n    42\n}";
        let lines = tokenize_lines(code, "rust");
        assert_eq!(lines.len(), 6);
        assert_eq!(lines[0][0].kind, TokenKind::Comment);
        assert_eq!(lines[1][0].kind, TokenKind::Macro);
        assert!(lines[2]
            .iter()
            .any(|t| t.kind == TokenKind::Keyword && t.text == "fn"));
        assert!(lines[2]
            .iter()
            .any(|t| t.kind == TokenKind::Function && t.text == "main"));
        assert!(lines[2]
            .iter()
            .any(|t| t.kind == TokenKind::Type && t.text == "u32"));
        assert!(lines[3]
            .iter()
            .any(|t| t.kind == TokenKind::Macro && t.text == "println!"));
        assert!(lines[3]
            .iter()
            .any(|t| t.kind == TokenKind::String && t.text == "\"hi\""));
        assert!(lines[4]
            .iter()
            .any(|t| t.kind == TokenKind::Number && t.text == "42"));
    }

    #[test]
    fn lexer_handles_ranges_methods_hex_raw_strings_nested_comments_and_glyph_widths() {
        let code = "/* outer /* inner */ still */\nlet r = 0..10;\nlet m = 1.0.max(2.0);\nlet s = 42.to_string();\nlet h = 0x1e-1;\nlet raw = r#\"line1\nline2\"#;";
        let lines = tokenize_lines(code, "rust");
        assert_eq!(lines[0].len(), 1);
        assert_eq!(lines[0][0].kind, TokenKind::Comment);

        // `0..10` must tokenize as Number("0"), Punct/Plain(".."), Number("10")
        let nums_l1: Vec<&str> = lines[1]
            .iter()
            .filter(|t| t.kind == TokenKind::Number)
            .map(|t| t.text.as_str())
            .collect();
        assert_eq!(nums_l1, vec!["0", "10"]);

        // `1.0.max(2.0)` -> numbers "1.0" and "2.0", function "max"
        let nums_l2: Vec<&str> = lines[2]
            .iter()
            .filter(|t| t.kind == TokenKind::Number)
            .map(|t| t.text.as_str())
            .collect();
        assert_eq!(nums_l2, vec!["1.0", "2.0"]);
        assert!(lines[2]
            .iter()
            .any(|t| t.kind == TokenKind::Function && t.text == "max"));

        // `42.to_string()` -> number "42", function "to_string"
        assert!(lines[3]
            .iter()
            .any(|t| t.kind == TokenKind::Number && t.text == "42"));
        assert!(lines[3]
            .iter()
            .any(|t| t.kind == TokenKind::Function && t.text == "to_string"));

        // `0x1e-1` -> numbers "0x1e" and "1"
        let nums_l4: Vec<&str> = lines[4]
            .iter()
            .filter(|t| t.kind == TokenKind::Number)
            .map(|t| t.text.as_str())
            .collect();
        assert_eq!(nums_l4, vec!["0x1e", "1"]);

        // Multi-line raw string spans lines 5 and 6
        assert!(lines[5].iter().any(|t| t.kind == TokenKind::String));
        assert!(lines[6].iter().any(|t| t.kind == TokenKind::String));

        // Half-width katakana is narrow; Emoji is wide.
        assert!(!is_wide_glyph('\u{FF71}'));
        assert!(is_wide_glyph('\u{1F680}'));
    }

    #[test]
    fn explicit_invalid_font_path_returns_err() {
        let res = render_code_card(
            &CodeCardSpec {
                code: "fn x() {}",
                language: "rust",
                title: Some("demo.rs"),
                theme: None,
                font_path: Some(Path::new("nonexistent_font_file_12345.ttf")),
                font_size: 20.0,
                line_numbers: true,
                start_line: 1,
                focus_lines: &[],
                dim_opacity: 0.35,
                badges: &[],
                border_radius: 12.0,
                padding: 20.0,
                scroll_y: 0.0,
            },
            400,
            200,
        );
        assert!(res.is_err());
    }

    #[test]
    fn renders_code_card_with_focus_and_badge_and_cjk_comment() {
        let code = "// \u{4E2D}\u{6587} comment\nlet x: u32 = 7;\nreturn x;";
        let focus = [LineRange::Single(2)];
        let badges = [CodeBadge {
            line: 2,
            text: "HOT".to_string(),
            color: Some([255, 100, 120]),
        }];
        let rendered = render_code_card(
            &CodeCardSpec {
                code,
                language: "rust",
                title: Some("sample.rs"),
                theme: Some("tokyo_night"),
                font_path: None,
                font_size: 18.0,
                line_numbers: true,
                start_line: 1,
                focus_lines: &focus,
                dim_opacity: 0.35,
                badges: &badges,
                border_radius: 12.0,
                padding: 20.0,
                scroll_y: 0.0,
            },
            640,
            240,
        );
        // On systems with a standard monospace font, verify non-empty pixels and badge color.
        if let Ok(buf) = rendered {
            assert_eq!(buf.width, 640);
            assert_eq!(buf.height, 240);
            assert!(buf.data.as_chunks::<4>().0.iter().any(|p| p[3] > 0));
            assert!(buf
                .data
                .as_chunks::<4>()
                .0
                .iter()
                .any(|p| p[0] > 200 && p[1] < 130 && p[2] < 140 && p[3] > 200));
        }
    }

    #[test]
    fn prerendered_code_card_matches_direct_render_and_preserves_rounded_border() {
        let Ok(fonts) = MonospaceFontSet::load(None) else {
            return;
        };
        let mut lines = Vec::new();
        for i in 1..=20 {
            lines.push(format!("let v_{i}: u32 = {i} * 2; // line {i}"));
        }
        let code = lines.join("\n");
        let focus = [LineRange::Range([4, 6])];
        let badges = [CodeBadge {
            line: 5,
            text: "FAST".to_string(),
            color: Some([80, 220, 160]),
        }];
        let base_spec = CodeCardSpec {
            code: &code,
            language: "rust",
            title: Some("scroll.rs"),
            theme: Some("tokyo_night"),
            font_path: None,
            font_size: 16.0,
            line_numbers: true,
            start_line: 1,
            focus_lines: &focus,
            dim_opacity: 0.4,
            badges: &badges,
            border_radius: 16.0,
            padding: 16.0,
            scroll_y: 42.0,
        };

        let pre = PreRenderedCodeCard::build(&base_spec, 480, 200, &fonts)
            .expect("build")
            .expect("fits strip cap");
        let scrolled = pre.compose_at_scroll(42.0);
        let direct = render_code_card_with_fonts(&base_spec, 480, 200, &fonts).expect("direct");

        // Interior code region must match direct render closely (exact parity on shared row renderer).
        let px_at = |buf: &RgbaBuffer, x: u32, y: u32| -> [u8; 4] {
            let i = ((y * buf.width + x) * 4) as usize;
            [buf.data[i], buf.data[i + 1], buf.data[i + 2], buf.data[i + 3]]
        };
        let mut interior_diff = 0usize;
        for y in 42..180 {
            for x in 8..472 {
                let a = px_at(&scrolled, x, y);
                let b = px_at(&direct, x, y);
                if a != b {
                    interior_diff += 1;
                }
            }
        }
        assert_eq!(
            interior_diff, 0,
            "PreRenderedCodeCard interior pixels must match render_code_card_with_fonts exactly"
        );

        // Rounded corner border pixels must retain chrome border tint (not flat bg overwrite).
        let theme = CodeTheme::from_name(Some("tokyo_night"));
        let mut border_tinted = 0usize;
        for y in 182..199 {
            for x in 1..20 {
                let px = px_at(&scrolled, x, y);
                if px[3] > 180
                    && (px[0] > theme.bg[0] + 5 || px[1] > theme.bg[1] + 5 || px[2] > theme.bg[2] + 5)
                {
                    border_tinted += 1;
                }
            }
        }
        assert!(
            border_tinted > 0,
            "Rounded bottom-left corner border must remain intact after scrolling"
        );
    }
}
