//! As much of YAML as OpenColorIO configurations are written in: mappings, lists, tags
//! (`!<Name>`), plain, quoted and block text, in blocks and in `{}` and `[]`.

/// A value, and the tag before it.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Node {
    pub tag: String,
    pub value: Value,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub enum Value {
    #[default]
    Null,
    Text(String),
    List(Vec<Node>),
    Map(Vec<(String, Node)>),
}

impl Node {
    fn of(value: Value) -> Node {
        Node {
            tag: String::new(),
            value,
        }
    }

    pub fn get(&self, key: &str) -> Option<&Node> {
        match &self.value {
            Value::Map(m) => m.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn text(&self) -> Option<&str> {
        match &self.value {
            Value::Text(t) => Some(t),
            _ => None,
        }
    }

    /// The text of `key`, or nothing.
    pub fn text_of(&self, key: &str) -> &str {
        self.get(key).and_then(Node::text).unwrap_or_default()
    }

    pub fn list(&self) -> &[Node] {
        match &self.value {
            Value::List(l) => l,
            _ => &[],
        }
    }

    pub fn map(&self) -> &[(String, Node)] {
        match &self.value {
            Value::Map(m) => m,
            _ => &[],
        }
    }

    /// Texts of a list, or of one text separated by commas or colons.
    pub fn texts(&self) -> Vec<String> {
        match &self.value {
            Value::Text(t) => t
                .split([',', ':'])
                .map(|t| t.trim().to_owned())
                .filter(|t| !t.is_empty())
                .collect(),
            Value::List(l) => l
                .iter()
                .filter_map(|n| n.text().map(str::to_owned))
                .collect(),
            _ => Vec::new(),
        }
    }

    pub fn number(&self) -> Option<f64> {
        self.text()?.parse().ok()
    }

    /// Numbers of a list; one number stands for itself.
    pub fn numbers(&self) -> Option<Vec<f64>> {
        match &self.value {
            Value::Text(_) => Some(vec![self.number()?]),
            Value::List(l) => l.iter().map(Node::number).collect(),
            _ => None,
        }
    }
}

struct Line {
    indent: usize,
    text: String,
}

/// How deep values may lie in each other.
const MAX_DEPTH: usize = 64;

struct Reader {
    lines: Vec<Line>,
    at: usize,
}

/// `text` without a comment at its end.
fn uncommented(text: &str) -> &str {
    let mut quote = None;
    let mut before = ' ';
    for (i, c) in text.char_indices() {
        match quote {
            Some(q) if c == q => quote = None,
            Some(_) => {}
            None if (c == '"' || c == '\'') && !before.is_alphanumeric() => quote = Some(c),
            None if c == '#' && before.is_whitespace() => return text[..i].trim_end(),
            None => {}
        }
        before = c;
    }
    text.trim_end()
}

/// Splits `key: value`; the key may be quoted.
fn key_of(text: &str) -> Option<(String, &str)> {
    if let Some(q) = text.chars().next().filter(|c| *c == '"' || *c == '\'') {
        let end = text[1..].find(q)? + 1;
        let rest = text[end + 1..].trim_start().strip_prefix(':')?;
        return Some((text[1..end].to_owned(), rest.trim_start()));
    }
    if text.starts_with(['{', '[', '!']) {
        return None;
    }
    let mut from = 0;
    while let Some(i) = text[from..].find(':').map(|i| i + from) {
        let after = &text[i + 1..];
        if after.is_empty() || after.starts_with(char::is_whitespace) {
            return Some((text[..i].trim_end().to_owned(), after.trim_start()));
        }
        from = i + 1;
    }
    None
}

/// Splits a tag off the start.
fn tag_of(text: &str) -> (String, &str) {
    let Some(rest) = text.strip_prefix('!') else {
        return (String::new(), text);
    };
    if let Some(rest) = rest.strip_prefix('<')
        && let Some(end) = rest.find('>')
    {
        return (rest[..end].to_owned(), rest[end + 1..].trim_start());
    }
    let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
    (rest[..end].to_owned(), rest[end..].trim_start())
}

impl Reader {
    /// The indent and text of the next line that has any.
    fn next(&mut self) -> Option<(usize, String)> {
        while let Some(l) = self.lines.get(self.at) {
            let text = uncommented(&l.text);
            if !text.is_empty() && !text.starts_with('#') {
                return Some((l.indent, text.to_owned()));
            }
            self.at += 1;
        }
        None
    }

    /// The value that begins with the next line, if that is at least `least` in.
    fn block(&mut self, least: usize, depth: usize) -> Result<Node, String> {
        if depth > MAX_DEPTH {
            return Err("values lie too deep in each other".into());
        }
        let Some((indent, text)) = self.next().filter(|(i, _)| *i >= least) else {
            return Ok(Node::default());
        };
        if text == "-" || text.starts_with("- ") {
            let mut list = Vec::new();
            while let Some((i, text)) = self.next() {
                if i != indent || !(text == "-" || text.starts_with("- ")) {
                    break;
                }
                let rest = text[1..].trim_start().to_owned();
                let inner = indent + (text.len() - rest.len()).max(1);
                if key_of(&rest).is_some() {
                    // A mapping that begins on the dash's line.
                    let line = &mut self.lines[self.at];
                    line.indent = inner;
                    line.text = rest;
                    list.push(self.block(inner, depth + 1)?);
                } else {
                    self.at += 1;
                    list.push(self.value(&rest, indent + 1, depth + 1)?);
                }
            }
            return Ok(Node::of(Value::List(list)));
        }
        if key_of(&text).is_some() {
            let mut map = Vec::new();
            while let Some((i, text)) = self.next() {
                if i != indent {
                    break;
                }
                let Some((key, rest)) = key_of(&text) else {
                    break;
                };
                let rest = rest.to_owned();
                self.at += 1;
                // (A list may be as far in as its key.)
                let list = self
                    .next()
                    .is_some_and(|(i, t)| i == indent && (t == "-" || t.starts_with("- ")));
                let least = if list { indent } else { indent + 1 };
                map.push((key, self.value(&rest, least, depth + 1)?));
            }
            return Ok(Node::of(Value::Map(map)));
        }
        self.at += 1;
        self.value(&text, indent, depth + 1)
    }

    /// The value whose text begins with `rest` (the lines after it are next), what belongs to it
    /// being at least `least` in.
    fn value(&mut self, rest: &str, least: usize, depth: usize) -> Result<Node, String> {
        let (tag, rest) = tag_of(rest);
        if rest.is_empty() {
            let mut node = self.block(least, depth + 1)?;
            if !tag.is_empty() {
                node.tag = tag;
            }
            return Ok(node);
        }
        let value = if rest.starts_with(['|', '>']) {
            let mut text = Vec::new();
            while let Some(l) = self.lines.get(self.at) {
                if !l.text.trim().is_empty() && l.indent < least {
                    break;
                }
                text.push(l.text.trim().to_owned());
                self.at += 1;
            }
            Value::Text(text.join("\n").trim().to_owned())
        } else if rest.starts_with(['{', '[', '"', '\'']) {
            // (It may go on over the lines after it.)
            let mut all = rest.to_owned();
            loop {
                let mut flow = Flow {
                    text: &all,
                    at: 0,
                    depth,
                };
                match flow.node() {
                    Ok(n) => break n.value,
                    Err(e) => {
                        let Some((_, more)) = self.next().filter(|_| e.is_empty()) else {
                            return Err(match e.is_empty() {
                                true => "a bracket or quote is not closed".into(),
                                false => e,
                            });
                        };
                        self.at += 1;
                        all.push(' ');
                        all.push_str(&more);
                    }
                }
            }
        } else {
            Value::Text(rest.to_owned())
        };
        Ok(Node { tag, value })
    }
}

/// Values in brackets. An error without text: the text ends too soon.
struct Flow<'a> {
    text: &'a str,
    at: usize,
    depth: usize,
}

impl Flow<'_> {
    fn peek(&mut self) -> Result<char, String> {
        let rest = &self.text[self.at..];
        self.at += rest.len() - rest.trim_start().len();
        self.text[self.at..].chars().next().ok_or_else(String::new)
    }

    fn quoted(&mut self, quote: char) -> Result<String, String> {
        self.at += 1;
        let mut out = String::new();
        let mut chars = self.text[self.at..].char_indices();
        while let Some((i, c)) = chars.next() {
            if c == quote {
                self.at += i + 1;
                return Ok(out);
            }
            match c {
                '\\' if quote == '"' => match chars.next() {
                    Some((_, 'n')) => out.push('\n'),
                    Some((_, 't')) => out.push('\t'),
                    Some((_, c)) => out.push(c),
                    None => break,
                },
                c => out.push(c),
            }
        }
        Err(String::new())
    }

    /// Plain text up to what ends it: a comma or a bracket, for a key also `: `.
    fn plain(&mut self, key: bool) -> String {
        let rest = &self.text[self.at..];
        let mut end = rest.len();
        for (i, c) in rest.char_indices() {
            let after = rest[i + c.len_utf8()..].chars().next();
            if matches!(c, ',' | ']' | '}')
                || key && c == ':' && after.is_none_or(char::is_whitespace)
            {
                end = i;
                break;
            }
        }
        self.at += end;
        rest[..end].trim().to_owned()
    }

    fn node(&mut self) -> Result<Node, String> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err("values lie too deep in each other".into());
        }
        let mut tag = String::new();
        if self.peek()? == '!' {
            let rest = &self.text[self.at..];
            let (t, after) = tag_of(rest);
            tag = t;
            self.at += rest.len() - after.len();
        }
        let value = match self.peek()? {
            '[' => {
                self.at += 1;
                let mut list = Vec::new();
                loop {
                    match self.peek()? {
                        ']' => break,
                        ',' => self.at += 1,
                        _ => list.push(self.node()?),
                    }
                }
                self.at += 1;
                Value::List(list)
            }
            '{' => {
                self.at += 1;
                let mut map = Vec::new();
                loop {
                    match self.peek()? {
                        '}' => break,
                        ',' => self.at += 1,
                        q => {
                            let key = match q {
                                '"' | '\'' => self.quoted(q)?,
                                _ => self.plain(true),
                            };
                            if self.peek()? != ':' {
                                return Err(format!("\u{201c}{key}\u{201d} has no value"));
                            }
                            self.at += 1;
                            let value = match self.peek()? {
                                ',' | '}' => Node::default(),
                                _ => self.node()?,
                            };
                            map.push((key, value));
                        }
                    }
                }
                self.at += 1;
                Value::Map(map)
            }
            q @ ('"' | '\'') => Value::Text(self.quoted(q)?),
            _ => Value::Text(self.plain(false)),
        };
        self.depth -= 1;
        Ok(Node { tag, value })
    }
}

/// Reads a document.
pub fn read(text: &str) -> Result<Node, String> {
    let lines = text
        .lines()
        .filter(|l| !l.starts_with("---") && !l.starts_with('%'))
        .map(|l| {
            let bare = l.trim_start_matches(' ');
            Line {
                indent: l.len() - bare.len(),
                text: bare.trim_end().to_owned(),
            }
        })
        .collect();
    let mut reader = Reader { lines, at: 0 };
    let node = reader.block(0, 0)?;
    match reader.next() {
        None => Ok(node),
        Some((_, text)) => Err(format!(
            "line {}: \u{201c}{text}\u{201d} was not expected",
            reader.at + 1
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_configurations_are_written_in_is_read() {
        let text = r#"
# A comment
version: 2.1
path: "a:b"   # one more
empty:
numbers: [1, -2.5e-3,
          3]
roles:
  scene: Linear (sRGB)
  "odd: name": 'it''s'
views:
- !<View> {name: One, space: "A, B", rule: X & Y}
- !<Views> [A - B, "C: D"]
spaces:
  - !<Space>
    name: First
    text: |
      Two lines
      # of text: with a colon

    from: !<Group>
      children:
        - !<Matrix> {matrix: [1, 0], direction: inverse}
        - !<File> {src: a.cube}
  - !<Space>
    name: Second
    from: !<Matrix> {}
plain:
  - a: 1
    b: 2
  - c
"#;
        let n = read(text).expect("read");
        assert_eq!(n.text_of("version"), "2.1");
        assert_eq!(n.text_of("path"), "a:b");
        assert_eq!(n.get("empty").expect("there").value, Value::Null);
        let numbers = n.get("numbers").and_then(Node::numbers).expect("numbers");
        assert_eq!(numbers, [1.0, -0.0025, 3.0]);
        assert_eq!(
            n.get("roles").expect("roles").text_of("scene"),
            "Linear (sRGB)"
        );
        assert_eq!(n.get("roles").expect("roles").map()[1].0, "odd: name");
        let views = n.get("views").expect("views").list();
        assert_eq!(
            (views[0].tag.as_str(), views[0].text_of("space")),
            ("View", "A, B")
        );
        assert_eq!(views[0].text_of("rule"), "X & Y");
        assert_eq!(
            (views[1].tag.as_str(), views[1].texts()),
            ("Views", vec!["A - B".into(), "C: D".into()])
        );
        let spaces = n.get("spaces").expect("spaces").list();
        assert_eq!(spaces.len(), 2);
        assert!(
            spaces[0]
                .text_of("text")
                .ends_with("# of text: with a colon")
        );
        let group = spaces[0].get("from").expect("from");
        assert_eq!(group.tag, "Group");
        let children = group.get("children").expect("children").list();
        assert_eq!((children.len(), children[1].text_of("src")), (2, "a.cube"));
        assert_eq!(spaces[1].get("from").expect("from").tag, "Matrix");
        let plain = n.get("plain").expect("plain").list();
        assert_eq!((plain[0].text_of("b"), plain[1].text()), ("2", Some("c")));
    }

    #[test]
    fn broken_text_is_refused_and_never_hangs() {
        for text in ["a: [1, 2", "a: {b c}", "a: \"open", "a: 1\n   - b\n x"] {
            assert!(read(text).is_err(), "{text}");
        }
        let deep = "[".repeat(100_000);
        assert!(read(&format!("a: {deep}")).is_err());
        let deep: String = (0..3000)
            .map(|k| format!("{}a:\n", " ".repeat(k)))
            .collect();
        assert!(read(&deep).is_err());
        assert_eq!(read("").expect("nothing").value, Value::Null);
    }
}
