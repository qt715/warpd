//! Persistent SQLite user-preference memory (port of `lfm3_loop/harness/preferences.py`):
//! Jaccard + substring + glob recall of stored policies, injected into the final user turn.

use anyhow::{Result, bail};
use parking_lot::Mutex;
use regex::Regex;
use rusqlite::{Connection, params};
use serde::Serialize;
use std::collections::HashSet;
use std::path::Path;
use std::sync::LazyLock;

#[derive(Debug, Clone, Serialize)]
pub struct UserPreference {
    pub id: i64,
    pub category: String,
    pub pattern: String,
    pub policy: String,
    pub note: String,
    pub match_count: i64,
    pub created_at: f64,
}

pub struct PreferenceDb {
    conn: Mutex<Connection>,
}

static TOKEN_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[a-z0-9]+").unwrap());
static WORD_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r#"[^\s'"`]+"#).unwrap());

fn tokens(text: &str) -> HashSet<String> {
    let low = text.to_lowercase();
    TOKEN_RE.find_iter(&low).map(|m| m.as_str()).filter(|t| t.chars().count() >= 2).map(String::from).collect()
}

/// `fnmatch.fnmatchcase` (shell glob: `*`, `?`, `[seq]`, `[!seq]`), whole-string match.
pub fn fnmatch(name: &str, pat: &str) -> bool {
    let n: Vec<char> = name.chars().collect();
    let p: Vec<char> = pat.chars().collect();
    fn class_match(p: &[char], mut i: usize, c: char) -> Option<(bool, usize)> {
        // p[i] == '['; returns (matched, index after ']').
        i += 1;
        let negate = i < p.len() && p[i] == '!';
        if negate {
            i += 1;
        }
        let start = i;
        let mut matched = false;
        while i < p.len() && (p[i] != ']' || i == start) {
            if i + 2 < p.len() && p[i + 1] == '-' && p[i + 2] != ']' {
                if p[i] <= c && c <= p[i + 2] {
                    matched = true;
                }
                i += 3;
            } else {
                if p[i] == c {
                    matched = true;
                }
                i += 1;
            }
        }
        if i >= p.len() {
            return None; // unterminated: '[' is literal
        }
        Some((matched != negate, i + 1))
    }
    fn rec(n: &[char], p: &[char], ni: usize, pi: usize) -> bool {
        if pi == p.len() {
            return ni == n.len();
        }
        match p[pi] {
            '*' => (ni..=n.len()).any(|k| rec(n, p, k, pi + 1)),
            '?' => ni < n.len() && rec(n, p, ni + 1, pi + 1),
            '[' => match class_match(p, pi, *n.get(ni).unwrap_or(&'\0')) {
                Some((m, next)) => ni < n.len() && m && rec(n, p, ni + 1, next),
                None => ni < n.len() && n[ni] == '[' && rec(n, p, ni + 1, pi + 1),
            },
            c => ni < n.len() && n[ni] == c && rec(n, p, ni + 1, pi + 1),
        }
    }
    rec(&n, &p, 0, 0)
}

impl PreferenceDb {
    /// Open an existing preference database (never creates directories outside the caller's control).
    pub fn open(path: &Path) -> Result<Self> {
        if !path.exists() {
            bail!("preferences db {} does not exist", path.display());
        }
        let conn = Connection::open(path)?;
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS user_preferences (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                category TEXT NOT NULL, pattern TEXT NOT NULL, policy TEXT NOT NULL, note TEXT NOT NULL,
                match_count INTEGER NOT NULL DEFAULT 0, created_at REAL NOT NULL);
             CREATE INDEX IF NOT EXISTS idx_pref_cat ON user_preferences(category, policy);",
        )?;
        Ok(Self { conn: Mutex::new(conn) })
    }

    pub fn in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        conn.execute_batch(
            "CREATE TABLE user_preferences (id INTEGER PRIMARY KEY AUTOINCREMENT, category TEXT NOT NULL,
             pattern TEXT NOT NULL, policy TEXT NOT NULL, note TEXT NOT NULL,
             match_count INTEGER NOT NULL DEFAULT 0, created_at REAL NOT NULL);",
        )?;
        Ok(Self { conn: Mutex::new(conn) })
    }

    pub fn add_preference(&self, category: &str, pattern: &str, policy: &str, note: &str) -> Result<i64> {
        if !matches!(policy, "confirm" | "allow" | "deny") {
            bail!("Unsupported policy={policy:?}; expected confirm|allow|deny.");
        }
        let conn = self.conn.lock();
        let existing: Option<i64> = conn
            .query_row("SELECT id FROM user_preferences WHERE category = ?1 AND pattern = ?2", params![category, pattern], |r| r.get(0))
            .ok();
        if let Some(id) = existing {
            conn.execute("UPDATE user_preferences SET policy = ?1, note = ?2 WHERE id = ?3", params![policy, note, id])?;
            return Ok(id);
        }
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0);
        conn.execute(
            "INSERT INTO user_preferences (category, pattern, policy, note, match_count, created_at) VALUES (?1, ?2, ?3, ?4, 0, ?5)",
            params![category, pattern, policy, note, now],
        )?;
        Ok(conn.last_insert_rowid())
    }

    pub fn list_all(&self) -> Result<Vec<UserPreference>> {
        let conn = self.conn.lock();
        let mut st = conn.prepare(
            "SELECT id, category, pattern, policy, note, match_count, created_at FROM user_preferences ORDER BY created_at DESC",
        )?;
        let rows = st.query_map([], |r| {
            Ok(UserPreference {
                id: r.get(0)?,
                category: r.get(1)?,
                pattern: r.get(2)?,
                policy: r.get(3)?,
                note: r.get(4)?,
                match_count: r.get(5)?,
                created_at: r.get(6)?,
            })
        })?;
        Ok(rows.collect::<std::result::Result<Vec<_>, _>>()?)
    }

    /// `match_preferences(query, top_k=3, min_overlap=0.15)`.
    pub fn match_preferences(&self, query: &str) -> Result<Vec<UserPreference>> {
        let q_toks = tokens(query);
        let q_low = query.to_lowercase();
        let q_words: Vec<&str> = WORD_RE.find_iter(&q_low).map(|m| m.as_str()).collect();
        let mut scored: Vec<(f64, UserPreference)> = Vec::new();
        for pref in self.list_all()? {
            let pat_low = pref.pattern.to_lowercase();
            let p_toks = tokens(&format!("{} {} {}", pref.category, pref.pattern, pref.note));
            let inter = q_toks.intersection(&p_toks).count();
            let union = q_toks.union(&p_toks).count().max(1);
            let jaccard = inter as f64 / union as f64;
            let sub_hit = if q_low.contains(&pat_low) { 0.40 } else { 0.0 };
            let glob_hit = if q_words.iter().any(|w| fnmatch(w, &pat_low)) { 0.50 } else { 0.0 };
            let pat_toks = tokens(&pref.pattern);
            let token_recall = inter as f64 / pat_toks.len().max(1) as f64;
            let score = jaccard.max(0.55 * token_recall) + f64::max(sub_hit, glob_hit);
            if score >= 0.15 {
                scored.push((score, pref));
            }
        }
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        let matched: Vec<UserPreference> = scored.into_iter().take(3).map(|(_, p)| p).collect();
        if !matched.is_empty() {
            let conn = self.conn.lock();
            for p in &matched {
                conn.execute("UPDATE user_preferences SET match_count = match_count + 1 WHERE id = ?1", params![p.id])?;
            }
        }
        Ok(matched)
    }
}
