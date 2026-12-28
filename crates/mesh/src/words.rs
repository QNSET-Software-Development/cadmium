//! Numbers in messages.

/// `n` with its thousands apart: `1,310,720`.
pub fn number(n: usize) -> String {
    let digits = n.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (k, d) in digits.chars().enumerate() {
        if k > 0 && (digits.len() - k).is_multiple_of(3) {
            out.push(',');
        }
        out.push(d);
    }
    out
}

/// `n` of something: `1 file`, `3 files`, `1,044 triangles`. (For words that take an "s".)
pub fn counted(n: usize, thing: &str) -> String {
    format!("{} {thing}{}", number(n), if n == 1 { "" } else { "s" })
}

/// How long ago something was: `just now`, `1 minute ago`, `3 hours ago`.
pub fn ago(time: std::time::Duration) -> String {
    let minutes = (time.as_secs() / 60) as usize;
    let said = match minutes {
        0 => return "just now".into(),
        1..60 => counted(minutes, "minute"),
        60..1440 => counted(minutes / 60, "hour"),
        _ => counted(minutes / 1440, "day"),
    };
    format!("{said} ago")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn times_are_told_roughly() {
        let after = |seconds| ago(std::time::Duration::from_secs(seconds));
        assert_eq!(
            (after(59), after(60)),
            ("just now".into(), "1 minute ago".into())
        );
        assert_eq!(
            (after(3 * 3600 + 5), after(90_000)),
            ("3 hours ago".into(), "1 day ago".into())
        );
    }

    #[test]
    fn numbers_read_as_they_are_written() {
        assert_eq!(number(0), "0");
        assert_eq!(number(999), "999");
        assert_eq!(number(1000), "1,000");
        assert_eq!(number(1_310_720), "1,310,720");
        assert_eq!(counted(1, "file"), "1 file");
        assert_eq!(counted(0, "Texture Set"), "0 Texture Sets");
        assert_eq!(counted(1044, "triangle"), "1,044 triangles");
    }
}
